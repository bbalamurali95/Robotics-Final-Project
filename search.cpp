#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <navigation/navigation.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <memory>
#include <thread>
#include <vector>

struct PersonEstimate {
    double x;
    double y;
    int count;
};

struct Waypoint {
    double x;
    double y;
    double yaw; 
};

// Warehouse AMCL spawn pose (from tb4_warehouse launch log)
const Waypoint START_POSE = {2.12, -21.30, 1.57};

// Step 4: Replace/expand these waypoints using RViz to cover every aisle & bay
// based on your measured detector range and ~70 deg horizontal camera FOV.
const std::vector<Waypoint> WAYPOINTS = {
    {2.031, -3.371, 1.57}, // 1.57 return to initial pose
    {11.067, -1.182, 1.57},
    {9.285, -9.913, 1.57},
    {9.276, -17.937, 1.57},
    {9.420, -23.227, 1.57},
    {-5.210, -23.453, 1.57},
    {-5.283, -11.465, 1.57},
    {-5.006, -2.078, 1.57},
    {1.035, 4.968, 1.57},
    {13.620, 6.353, 1.57},
    {13.114, 22.170, 1.57},
    {-13.006, 13.597, 1.57},
    {0.442, 15.937, 1.57},
    {-8.511, 10.986, 1.57},
    {-12.099, 0.246, 1.57},
    {-12.618, -22.904, 1.57}

};

// Merging & depth filter parameters
const double MERGE_RADIUS_M = 1.5;
const double MIN_VALID_DEPTH_M = 0.25;
const double MAX_VALID_DEPTH_M = 8.0; // Tighten to your measured reliable range
const size_t DEPTH_BUFFER_MAX = 40;

// Global state (procedural style)
std::deque<sensor_msgs::msg::Image::SharedPtr> depth_buffer;
sensor_msgs::msg::CameraInfo::SharedPtr latest_cam_info;
std::vector<PersonEstimate> people;

rclcpp::Node::SharedPtr node;
rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub;
std::unique_ptr<tf2_ros::Buffer> tf_buffer;
std::shared_ptr<tf2_ros::TransformListener> tf_listener;

int64_t stamp_to_ns(const builtin_interfaces::msg::Time &t) {
    return static_cast<int64_t>(t.sec) * 1000000000LL + static_cast<int64_t>(t.nanosec);
}

geometry_msgs::msg::Pose::SharedPtr make_pose(const Waypoint &wp) {
    auto p = std::make_shared<geometry_msgs::msg::Pose>();
    p->position.x = wp.x;
    p->position.y = wp.y;
    p->position.z = 0.0;
    p->orientation.z = std::sin(wp.yaw / 2.0);
    p->orientation.w = std::cos(wp.yaw / 2.0);
    return p;
}

void depth_callback(const sensor_msgs::msg::Image::SharedPtr msg) {
    depth_buffer.push_back(msg);
    if (depth_buffer.size() > DEPTH_BUFFER_MAX) {
        depth_buffer.pop_front();
    }
}

void cam_info_callback(const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
    latest_cam_info = msg;
}

sensor_msgs::msg::Image::SharedPtr find_closest_depth(const builtin_interfaces::msg::Time &target_stamp) {
    if (depth_buffer.empty()) return nullptr;

    int64_t target_ns = stamp_to_ns(target_stamp);
    sensor_msgs::msg::Image::SharedPtr best = depth_buffer.back();
    int64_t best_diff = std::llabs(stamp_to_ns(best->header.stamp) - target_ns);

    for (const auto &img : depth_buffer) {
        int64_t diff = std::llabs(stamp_to_ns(img->header.stamp) - target_ns);
        if (diff < best_diff) {
            best_diff = diff;
            best = img;
        }
    }

    // Reject stale depth frames more than 0.15 s away from the color image
    if (best_diff > 150000000LL) return nullptr;
    return best;
}

double get_median_depth(const sensor_msgs::msg::Image::SharedPtr &depth_img,
                        const vision_msgs::msg::BoundingBox2D &bbox) {
    if (!depth_img || depth_img->encoding != "32FC1") return -1.0;

    // Sample the central 40% of the bounding box to avoid wall pixels behind the person
    int u_min = std::max(0, static_cast<int>(bbox.center.position.x - 0.15 * bbox.size_x));
    int u_max = std::min(static_cast<int>(depth_img->width) - 1,
                         static_cast<int>(bbox.center.position.x + 0.15 * bbox.size_x));
    int v_min = std::max(0, static_cast<int>(bbox.center.position.y - 0.15 * bbox.size_y));
    int v_max = std::min(static_cast<int>(depth_img->height) - 1,
                         static_cast<int>(bbox.center.position.y + 0.15 * bbox.size_y));

    std::vector<double> valid_depths;
    for (int v = v_min; v <= v_max; v++) {
        const float *row = reinterpret_cast<const float *>(
            &depth_img->data[v * depth_img->step]);
        for (int u = u_min; u <= u_max; u++) {
            double d = static_cast<double>(row[u]);
            if (std::isfinite(d) && d >= MIN_VALID_DEPTH_M && d <= MAX_VALID_DEPTH_M) {
                valid_depths.push_back(d);
            }
        }
    }

    if (valid_depths.empty()) return -1.0;
    size_t mid = valid_depths.size() / 10;
    std::nth_element(valid_depths.begin(), valid_depths.begin() + mid, valid_depths.end());
    return valid_depths[mid];
}

void publish_markers() {
    visualization_msgs::msg::MarkerArray arr;
    int id = 0;

    for (const auto &p : people) {
        if (p.count < 3) continue; // Ignore single-detection false positives

        visualization_msgs::msg::Marker m;
        m.header.frame_id = "map";
        m.header.stamp = node->now();
        m.ns = "detected_people";
        m.id = id++;
        m.type = visualization_msgs::msg::Marker::CYLINDER;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.pose.position.x = p.x;
        m.pose.position.y = p.y;
        m.pose.position.z = 0.85;
        m.pose.orientation.w = 1.0;
        m.scale.x = 0.45;
        m.scale.y = 0.45;
        m.scale.z = 1.70;
        m.color.r = 0.1f;
        m.color.g = 0.9f;
        m.color.b = 0.2f;
        m.color.a = 0.9f;
        arr.markers.push_back(m);
    }

    marker_pub->publish(arr);
}

void detections_callback(const vision_msgs::msg::Detection2DArray::SharedPtr msg) {
    if (!latest_cam_info || msg->detections.empty()) return;

    auto depth_img = find_closest_depth(msg->header.stamp);
    if (!depth_img) return;

    double fx = latest_cam_info->k[0];
    double cx = latest_cam_info->k[2];
    double fy = latest_cam_info->k[4];
    double cy = latest_cam_info->k[5];

    for (const auto &det : msg->detections) {
        double d = get_median_depth(depth_img, det.bbox);
        if (d <= 0.0) continue;

        double u = det.bbox.center.position.x;
        double v = det.bbox.center.position.y;

        // Pinhole model in camera optical frame (X right, Y down, Z forward)
        geometry_msgs::msg::PointStamped pt_cam, pt_map;
        pt_cam.header = msg->header; // Image timestamp + oakd_rgb_camera_optical_frame
        pt_cam.point.x = (u - cx) * d / fx;
        pt_cam.point.y = (v - cy) * d / fy;
        pt_cam.point.z = d;

        try {
            // Transform at the image's exact timestamp
            tf_buffer->transform(pt_cam, pt_map, "map", tf2::durationFromSec(0.1));
        } catch (const tf2::TransformException &ex) {
            RCLCPP_WARN(node->get_logger(), "TF2 transform failed: %s", ex.what());
            continue;
        }

        // Merge with existing person within M = 0.6 m (running average)
        bool merged = false;
        for (auto &p : people) {
            double dist = std::hypot(pt_map.point.x - p.x, pt_map.point.y - p.y);
            if (dist < MERGE_RADIUS_M) {
                p.x = (p.x * p.count + pt_map.point.x) / (p.count + 1);
                p.y = (p.y * p.count + pt_map.point.y) / (p.count + 1);
                p.count += 1;
                merged = true;
                break;
            }
        }

        if (!merged) {
            people.push_back({pt_map.point.x, pt_map.point.y, 1});
            RCLCPP_INFO(node->get_logger(), "New candidate person at map (%.2f, %.2f)",
                        pt_map.point.x, pt_map.point.y);
        }
    }

    publish_markers();
}

void wait_and_spin(Navigator &navigator) {
    while (rclcpp::ok() && !navigator.IsTaskComplete()) {
        rclcpp::spin_some(node);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

void dwell_and_spin(double seconds) {
    auto end = std::chrono::steady_clock::now() +
               std::chrono::milliseconds(static_cast<int>(seconds * 1000.0));
    while (rclcpp::ok() && std::chrono::steady_clock::now() < end) {
        rclcpp::spin_some(node);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);

    // Node for sensor subscriptions, TF2, and RViz markers
    node = rclcpp::Node::make_shared("search");
    tf_buffer = std::make_unique<tf2_ros::Buffer>(node->get_clock());
    tf_listener = std::make_shared<tf2_ros::TransformListener>(*tf_buffer);

    auto det_sub = node->create_subscription<vision_msgs::msg::Detection2DArray>(
        "/person_detections", 10, &detections_callback);
    auto depth_sub = node->create_subscription<sensor_msgs::msg::Image>(
        "/rgbd_camera/depth_image", 10, &depth_callback);
    auto info_sub = node->create_subscription<sensor_msgs::msg::CameraInfo>(
        "/rgbd_camera/camera_info", 10, &cam_info_callback);
    marker_pub = node->create_publisher<visualization_msgs::msg::MarkerArray>(
        "/detected_people_markers", 10);

    // MRTP Navigator node for Nav2 GoToPose and Spin actions
    Navigator navigator(true, false);
    navigator.SetInitialPose(make_pose(START_POSE));
    navigator.WaitUntilNav2Active();

    // Give TF2 and camera_info a moment to populate before moving
    dwell_and_spin(1.0);

    for (size_t i = 0; i < WAYPOINTS.size() && rclcpp::ok(); i++) {
        RCLCPP_INFO(node->get_logger(), "Driving to waypoint %zu/%zu: (%.2f, %.2f)",
                    i + 1, WAYPOINTS.size(), WAYPOINTS[i].x, WAYPOINTS[i].y);
        navigator.GoToPose(make_pose(WAYPOINTS[i]));
        wait_and_spin(navigator);

        if (navigator.GetResult() != rclcpp_action::ResultCode::SUCCEEDED) {
            RCLCPP_WARN(node->get_logger(), "Waypoint %zu did not succeed; spinning here anyway.", i + 1);
        }

        // Sweep 360 deg in four 90 deg steps with a brief stationary pause after each turn
        for (int turn = 0; turn < 6 && rclcpp::ok(); turn++) {
            dwell_and_spin(1.2);
            navigator.Spin(1.05);
            wait_and_spin(navigator);
        }
    }

    // Return to starting pose
    RCLCPP_INFO(node->get_logger(), "Search complete. Returning to start (%.2f, %.2f).",
                START_POSE.x, START_POSE.y);
    navigator.GoToPose(make_pose(START_POSE));
    wait_and_spin(navigator);

    // Print final summary (confirmed people with >= 2 detections)
    RCLCPP_INFO(node->get_logger(), "===== FINAL DETECTED PEOPLE =====");
    int confirmed = 0;
    for (const auto &p : people) {
        if (p.count < 3) continue;
        confirmed++;
        RCLCPP_INFO(node->get_logger(), "Person %d: map (x = %.2f, y = %.2f) | detections = %d",
                    confirmed, p.x, p.y, p.count);
    }
    if (confirmed == 0) {
        RCLCPP_INFO(node->get_logger(), "No confirmed people detected.");
    }

    marker_pub.reset();
    tf_listener.reset();
    tf_buffer.reset();
    node.reset();

    rclcpp::shutdown();
    return 0;
}

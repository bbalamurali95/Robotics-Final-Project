#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <memory>
#include <string>
#include <vector>

// Tune and justify these values in your report
const float CONF_THRESHOLD = 0.60f;
const float NMS_THRESHOLD = 0.45f;
const double MIN_PERIOD_SEC = 0.25; // Process at most ~4 frames/sec

// Global ROS objects and detector state
rclcpp::Node::SharedPtr node;
rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr det_pub;
std::unique_ptr<cv::dnn::DetectionModel> detector_model;
rclcpp::Time last_proc_time(0, 0, RCL_ROS_TIME);
bool first_frame = true;

void image_callback(const sensor_msgs::msg::Image::SharedPtr msg) {
    rclcpp::Time now = node->now();
    if (!first_frame) {
        double dt = (now - last_proc_time).seconds();
        if (dt >= 0.0 && dt < MIN_PERIOD_SEC) {
            return;
        }
    }
    last_proc_time = now;
    first_frame = false;

    cv_bridge::CvImageConstPtr cv_ptr;
    try {
        cv_ptr = cv_bridge::toCvShare(msg, "bgr8");
    } catch (const cv_bridge::Exception &ex) {
        RCLCPP_WARN(node->get_logger(), "cv_bridge error: %s", ex.what());
        return;
    }

    const cv::Mat &frame = cv_ptr->image;
    if (frame.empty()) return;

    std::vector<int> class_ids;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;
    detector_model->detect(frame, class_ids, confidences, boxes, CONF_THRESHOLD, NMS_THRESHOLD);

    vision_msgs::msg::Detection2DArray out_msg;
    out_msg.header = msg->header; // Preserve exact capture timestamp and optical frame

    for (size_t i = 0; i < class_ids.size(); i++) {
        // COCO class 0 is "person"
        if (class_ids[i] != 0) continue;

        vision_msgs::msg::Detection2D det;
        det.header = msg->header;
        det.bbox.center.position.x = boxes[i].x + 0.5 * boxes[i].width;
        det.bbox.center.position.y = boxes[i].y + 0.5 * boxes[i].height;
        det.bbox.size_x = static_cast<double>(boxes[i].width);
        det.bbox.size_y = static_cast<double>(boxes[i].height);

        vision_msgs::msg::ObjectHypothesisWithPose hyp;
        hyp.hypothesis.class_id = "person";
        hyp.hypothesis.score = static_cast<double>(confidences[i]);
        det.results.push_back(hyp);

        out_msg.detections.push_back(det);
    }

    det_pub->publish(out_msg);
}

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    node = rclcpp::Node::make_shared("detector");

    std::string pkg_share = ament_index_cpp::get_package_share_directory("search");
    std::string cfg_path = pkg_share + "/models/yolov4-tiny.cfg";
    std::string weights_path = pkg_share + "/models/yolov4-tiny.weights";

    RCLCPP_INFO(node->get_logger(), "Loading YOLOv4-tiny from %s", pkg_share.c_str());
    cv::dnn::Net net = cv::dnn::readNetFromDarknet(cfg_path, weights_path);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);

    detector_model = std::make_unique<cv::dnn::DetectionModel>(net);
    detector_model->setInputParams(1.0 / 255.0, cv::Size(416, 416), cv::Scalar(), true, false);

    auto img_sub = node->create_subscription<sensor_msgs::msg::Image>(
        "/rgbd_camera/image", 10, &image_callback);
    det_pub = node->create_publisher<vision_msgs::msg::Detection2DArray>(
        "/person_detections", 10);

    RCLCPP_INFO(node->get_logger(), "Detector node ready.");
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}

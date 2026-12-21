// SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
// Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "cuda_buffer/cuda_buffer_api.hpp"
#include "isaac_ros_unet/unet_decoder_node.hpp"

namespace
{
using namespace std::chrono_literals;
using TensorList = isaac_ros_tensor_msgs::msg::TensorList;
using Image = sensor_msgs::msg::Image;
using Decoder = nvidia::isaac_ros::unet::UNetDecoderNode;

class UNetDecoderOutputTest
  : public testing::TestWithParam<std::tuple<std::string, std::string>>
{
protected:
  void SetUp() override {rclcpp::init(0, nullptr);}
  void TearDown() override {rclcpp::shutdown();}

  template<typename T>
  void CheckOutput(
    const std::string & output_type, const std::vector<T> & input,
    int64_t channels, const std::vector<uint8_t> & expected)
  {
    const auto & [layout, encoding] = GetParam();
    rclcpp::NodeOptions options;
    options.use_intra_process_comms(true);
    options.append_parameter_override("network_output_type", output_type);
    options.append_parameter_override("data_format", layout);
    options.append_parameter_override("color_segmentation_mask_encoding", encoding);
    options.append_parameter_override(
      "color_palette", std::vector<int64_t>{0x123456, 0x789ABC, 0xDEF012});
    auto decoder = std::make_shared<Decoder>(options);
    auto driver = std::make_shared<rclcpp::Node>("decoder_test_driver", options);
    auto publisher = driver->create_publisher<TensorList>("tensor_sub", 10);
    Image::ConstSharedPtr raw;
    Image::ConstSharedPtr colored;
    rclcpp::SubscriptionOptions subscription_options;
    subscription_options.acceptable_buffer_backends = "any";
    auto raw_sub = driver->create_subscription<Image>(
      "unet/raw_segmentation_mask", 10,
      [&raw](Image::ConstSharedPtr msg) {raw = std::move(msg);}, subscription_options);
    auto color_sub = driver->create_subscription<Image>(
      "unet/colored_segmentation_mask", 10,
      [&colored](Image::ConstSharedPtr msg) {colored = std::move(msg);}, subscription_options);
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(decoder);
    executor.add_node(driver);
    const auto discovery_deadline = std::chrono::steady_clock::now() + 10s;
    while ((publisher->get_subscription_count() == 0 ||
      raw_sub->get_publisher_count() == 0 || color_sub->get_publisher_count() == 0) &&
      std::chrono::steady_clock::now() < discovery_deadline)
    {
      executor.spin_some();
      rclcpp::sleep_for(5ms);
    }
    ASSERT_GT(publisher->get_subscription_count(), 0u);
    ASSERT_GT(raw_sub->get_publisher_count(), 0u);
    ASSERT_GT(color_sub->get_publisher_count(), 0u);

    auto stream = nvidia::isaac_ros::common::createCudaStream("decoder_test");
    auto message = std::make_unique<TensorList>();
    message->header.frame_id = "test_camera";
    message->header.stamp.sec = 12;
    message->header.stamp.nanosec = 345;
    message->names.push_back("network_output");
    message->tensors.emplace_back();
    auto & tensor = message->tensors.back();
    tensor.dtype_code = output_type == "argmax" ? 0 : 2;  // DLPack int / float.
    tensor.dtype_bits = sizeof(T) * 8;
    tensor.dtype_lanes = 1;
    if (layout == "NCHW") {
      tensor.shape = {1, channels, 2, 3};
    } else if (layout == "NHWC") {
      tensor.shape = {1, 2, 3, channels};
    } else {
      tensor.shape = {2, 3, channels};
    }
    // Exercise a tensor view into an allocation, including explicit dense strides.
    tensor.strides.resize(tensor.shape.size());
    int64_t stride = 1;
    for (size_t i = tensor.shape.size(); i > 0; --i) {
      tensor.strides[i - 1] = stride;
      stride *= tensor.shape[i - 1];
    }
    tensor.byte_offset = 8;
    tensor.data = cuda_buffer_backend::allocate_buffer(8 + input.size() * sizeof(T));
    {
      auto handle = cuda_buffer_backend::from_output_buffer(tensor.data, *stream);
      ASSERT_EQ(cudaSuccess, cudaMemsetAsync(handle.get_ptr(), 0, 8, *stream));
      ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(
          handle.get_ptr() + 8, input.data(), input.size() * sizeof(T),
          cudaMemcpyHostToDevice, *stream));
      ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(*stream));
    }
    publisher->publish(std::move(message));
    const auto output_deadline = std::chrono::steady_clock::now() + 10s;
    while ((!raw || !colored) && std::chrono::steady_clock::now() < output_deadline) {
      executor.spin_some();
      rclcpp::sleep_for(5ms);
    }
    ASSERT_NE(raw, nullptr);
    ASSERT_NE(colored, nullptr);
    for (const auto & image : {raw, colored}) {
      EXPECT_EQ(image->width, 3u);
      EXPECT_EQ(image->height, 2u);
      EXPECT_EQ(image->header.frame_id, "test_camera");
      EXPECT_EQ(image->header.stamp.sec, 12);
      EXPECT_EQ(image->header.stamp.nanosec, 345u);
      EXPECT_EQ(image->is_bigendian, 0u);
    }
    EXPECT_EQ(raw->encoding, "mono8");
    EXPECT_EQ(raw->step, 3u);
    EXPECT_EQ(colored->encoding, encoding);
    EXPECT_EQ(colored->step, 9u);
    ASSERT_EQ(raw->data.size(), 6u);
    ASSERT_EQ(colored->data.size(), 18u);
    std::vector<uint8_t> raw_pixels(6);
    std::vector<uint8_t> color_pixels(18);
    {
      auto raw_handle = cuda_buffer_backend::from_input_buffer(raw->data, *stream);
      auto color_handle = cuda_buffer_backend::from_input_buffer(colored->data, *stream);
      ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(
          raw_pixels.data(), raw_handle.get_ptr(), raw_pixels.size(),
          cudaMemcpyDeviceToHost, *stream));
      ASSERT_EQ(cudaSuccess, cudaMemcpyAsync(
          color_pixels.data(), color_handle.get_ptr(), color_pixels.size(),
          cudaMemcpyDeviceToHost, *stream));
      ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(*stream));
    }
    EXPECT_EQ(raw_pixels, expected);
    const std::array<std::array<uint8_t, 3>, 3> colors{{
      {0x12, 0x34, 0x56}, {0x78, 0x9A, 0xBC}, {0xDE, 0xF0, 0x12}}};
    std::vector<uint8_t> expected_colors;
    for (const auto label : expected) {
      const auto & color = colors.at(label);
      expected_colors.push_back(color[encoding == "rgb8" ? 0 : 2]);
      expected_colors.push_back(color[1]);
      expected_colors.push_back(color[encoding == "rgb8" ? 2 : 0]);
    }
    EXPECT_EQ(color_pixels, expected_colors);
  }
};

TEST_P(UNetDecoderOutputTest, SoftmaxProducesExpectedLabelsAndColors)
{
  const std::vector<float> hwc{
    .8f, .1f, .1f, .1f, .8f, .1f, .1f, .1f, .8f,
    .5f, .5f, .0f, .0f, .4f, .6f, .2f, .6f, .2f};
  const std::vector<float> nchw{
    .8f, .1f, .1f, .5f, .0f, .2f,
    .1f, .8f, .1f, .5f, .4f, .6f,
    .1f, .1f, .8f, .0f, .6f, .2f};
  CheckOutput<float>(
    "softmax", std::get<0>(GetParam()) == "NCHW" ? nchw : hwc,
    3, {0, 1, 2, 0, 2, 1});
}

TEST_P(UNetDecoderOutputTest, SigmoidProducesExpectedLabelsAndColors)
{
  CheckOutput<float>("sigmoid", {0.f, .49f, .5f, .51f, 1.f, .1f}, 1, {0, 0, 1, 1, 1, 0});
}

TEST_P(UNetDecoderOutputTest, Int32ArgmaxProducesExpectedLabelsAndColors)
{
  CheckOutput<int32_t>("argmax", {0, 1, 2, 2, 1, 0}, 1, {0, 1, 2, 2, 1, 0});
}

TEST_P(UNetDecoderOutputTest, Int64ArgmaxProducesExpectedLabelsAndColors)
{
  CheckOutput<int64_t>("argmax", {0, 1, 2, 2, 1, 0}, 1, {0, 1, 2, 2, 1, 0});
}

INSTANTIATE_TEST_SUITE_P(
  LayoutAndEncoding, UNetDecoderOutputTest,
  testing::Combine(
    testing::Values("NCHW", "NHWC", "HWC"), testing::Values("rgb8", "bgr8")));
}  // namespace

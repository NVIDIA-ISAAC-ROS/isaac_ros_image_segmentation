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

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "isaac_ros_unet_kernels/segmentation_mask_colorizer.cu.hpp"
#include "isaac_ros_unet_kernels/segmentation_postprocessor.cu.hpp"

namespace nvidia::isaac_ros
{
namespace
{

template<typename T>
ArrayView<T> DeviceBuffer(const std::vector<T> & values)
{
  T * ptr = nullptr;
  auto status = cudaMallocManaged(&ptr, values.size() * sizeof(T));
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
  ArrayView<T> buffer;
  buffer.data.reset(ptr);
  buffer.size = values.size();
  std::copy(values.begin(), values.end(), ptr);
  return buffer;
}

class SegmentationKernelsTest : public testing::TestWithParam<DataFormat> {};

TEST_P(SegmentationKernelsTest, SoftmaxSelectsClassForEachPixel)
{
  // Six pixels, including a tie that must select the first maximum.
  const std::vector<float> hwc{
    .8f, .1f, .1f, .1f, .8f, .1f, .1f, .1f, .8f,
    .5f, .5f, .0f, .0f, .4f, .6f, .2f, .6f, .2f};
  const std::vector<float> nchw{
    .8f, .1f, .1f, .5f, .0f, .2f,
    .1f, .8f, .1f, .5f, .4f, .6f,
    .1f, .1f, .8f, .0f, .6f, .2f};
  auto input = DeviceBuffer(GetParam() == DataFormat::kNCHW ? nchw : hwc);
  auto output = DeviceBuffer<uint8_t>(std::vector<uint8_t>(6, 255));
  cuda_postprocess(
    NetworkOutputType::kSoftmax, GetParam(), {2, 3, 3},
    input.data.get(), output.data.get(), nullptr);
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  EXPECT_EQ((std::vector<uint8_t>{0, 1, 2, 0, 2, 1}),
    std::vector<uint8_t>(output.data.get(), output.data.get() + 6));
}

TEST_P(SegmentationKernelsTest, SigmoidThresholdIncludesHalf)
{
  auto input = DeviceBuffer<float>({0.f, .49f, .5f, .51f, 1.f, .1f});
  auto output = DeviceBuffer<uint8_t>(std::vector<uint8_t>(6, 255));
  cuda_postprocess(
    NetworkOutputType::kSigmoid, GetParam(), {2, 3, 1},
    input.data.get(), output.data.get(), nullptr);
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  EXPECT_EQ((std::vector<uint8_t>{0, 0, 1, 1, 1, 0}),
    std::vector<uint8_t>(output.data.get(), output.data.get() + 6));
}

TEST_P(SegmentationKernelsTest, CopiesInt32AndInt64ClassLabels)
{
  auto input32 = DeviceBuffer<int32_t>({0, 1, 2, 254, 255, 3});
  auto input64 = DeviceBuffer<int64_t>({0, 1, 2, 254, 255, 3});
  auto output = DeviceBuffer<uint8_t>(std::vector<uint8_t>(6, 99));
  CopyTensorData(
    NetworkOutputType::kArgmax, GetParam(), {2, 3, 1},
    input32.data.get(), output.data.get(), nullptr);
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  const std::vector<uint8_t> expected{0, 1, 2, 254, 255, 3};
  EXPECT_EQ(expected, std::vector<uint8_t>(output.data.get(), output.data.get() + 6));
  std::fill_n(output.data.get(), 6, 99);
  CopyTensorData(
    NetworkOutputType::kArgmax, GetParam(), {2, 3, 1},
    input64.data.get(), output.data.get(), nullptr);
  ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
  EXPECT_EQ(expected, std::vector<uint8_t>(output.data.get(), output.data.get() + 6));
}

INSTANTIATE_TEST_SUITE_P(
  Layouts, SegmentationKernelsTest,
  testing::Values(DataFormat::kNCHW, DataFormat::kNHWC, DataFormat::kHWC));

TEST(SegmentationColorizerTest, RgbAndBgrUsePaletteAndWrapClassIndices)
{
  auto labels = DeviceBuffer<uint8_t>({0, 1, 2, 3, 4, 255});
  auto palette = DeviceBuffer<int64_t>({0x123456, 0x789ABC, 0xDEF012});
  auto output = DeviceBuffer<uint8_t>(std::vector<uint8_t>(18, 0));
  const std::vector<uint8_t> rgb{
    0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x12,
    0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0x12, 0x34, 0x56};
  for (const auto encoding : {ColorImageEncodings::kRGB8, ColorImageEncodings::kBGR8}) {
    ColorizeSegmentationMask(
      output.data.get(), 3, 2, encoding, labels.data.get(), palette, nullptr);
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    auto expected = rgb;
    if (encoding == ColorImageEncodings::kBGR8) {
      for (size_t i = 0; i < expected.size(); i += 3) {
        std::swap(expected[i], expected[i + 2]);
      }
    }
    EXPECT_EQ(expected, std::vector<uint8_t>(output.data.get(), output.data.get() + 18));
  }
}

}  // namespace
}  // namespace nvidia::isaac_ros

# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0


"""Check decoder pixels through ROS topics using fixed tensors, without inference."""

import time

from isaac_ros_tensor_msgs.msg import TensorList
from isaac_ros_test import IsaacROSBaseTest
import launch
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode
import launch_testing
import numpy as np
import pytest
import rclpy
from sensor_msgs.msg import Image
from tensor_msgs.msg import ExperimentalTensor


# name, network output type, tensor layout, color encoding
DECODERS = [
    ('softmax_nhwc', 'softmax', 'NHWC', 'rgb8'),
    ('softmax_nchw', 'softmax', 'NCHW', 'bgr8'),
    ('softmax_hwc', 'softmax', 'HWC', 'rgb8'),
    ('sigmoid', 'sigmoid', 'NHWC', 'bgr8'),
    ('argmax', 'argmax', 'NHWC', 'rgb8'),
]


@pytest.mark.rostest
def generate_test_description():
    """Launch only decoder components, one for each configuration under test."""
    nodes = [ComposableNode(
        name='decoder',
        namespace=IsaacROSUNetDecoderTest.generate_namespace(name),
        package='isaac_ros_unet',
        plugin='nvidia::isaac_ros::unet::UNetDecoderNode',
        parameters=[{
            'network_output_type': output_type,
            'data_format': layout,
            'color_segmentation_mask_encoding': encoding,
            'color_palette': [0x123456, 0x789ABC, 0xDEF012],
        }],
    ) for name, output_type, layout, encoding in DECODERS]
    container = ComposableNodeContainer(
        name='decoder_test_container', namespace='',
        package='rclcpp_components', executable='component_container_mt',
        composable_node_descriptions=nodes, output='screen')
    return launch.LaunchDescription([container, launch_testing.actions.ReadyToTest()])


class IsaacROSUNetDecoderTest(IsaacROSBaseTest):
    """Assert exact labels, colors, dimensions, and headers from the launched decoder."""

    def test_decoder_outputs(self):
        """Exercise softmax layouts, sigmoid threshold, and int32/int64 class labels."""
        for name, output_type, layout, encoding in DECODERS:
            dtypes = (np.int32, np.int64) if output_type == 'argmax' else (np.float32,)
            for dtype in dtypes:
                with self.subTest(decoder=name, dtype=dtype):
                    self.check_output(name, output_type, layout, encoding, dtype)

    def check_output(self, name, output_type, layout, encoding, dtype):
        """Publish a CPU tensor and compare both returned masks against fixed values."""
        if output_type == 'softmax':
            values = np.array([
                [.8, .1, .1], [.1, .8, .1], [.1, .1, .8],
                [.5, .5, 0.], [0., .4, .6], [.2, .6, .2],
            ], dtype=dtype).reshape(2, 3, 3)
            expected = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.uint8)
        elif output_type == 'sigmoid':
            values = np.array([0., .49, .5, .51, 1., .1], dtype=dtype).reshape(2, 3, 1)
            expected = np.array([[0, 0, 1], [1, 1, 0]], dtype=np.uint8)
        else:
            values = np.array([0, 1, 2, 2, 1, 0], dtype=dtype).reshape(2, 3, 1)
            expected = np.array([[0, 1, 2], [2, 1, 0]], dtype=np.uint8)
        if layout == 'NCHW':
            values = values.transpose(2, 0, 1)[np.newaxis, ...]
        elif layout == 'NHWC':
            values = values[np.newaxis, ...]
        values = np.ascontiguousarray(values)
        tensor = ExperimentalTensor()
        tensor.shape = list(values.shape)
        tensor.dtype_code = 0 if output_type == 'argmax' else 2
        tensor.dtype_bits = values.dtype.itemsize * 8
        tensor.dtype_lanes = 1
        tensor.data = values.tobytes()
        message = TensorList()
        message.names = ['network_output']
        message.tensors = [tensor]
        message.header.frame_id = name
        message.header.stamp.sec = 12
        # Distinguish the two messages sent to the argmax decoder.
        message.header.stamp.nanosec = tensor.dtype_bits

        namespace = self.generate_namespace(name)
        publisher = self.node.create_publisher(TensorList, namespace + '/tensor_sub', 10)
        received = {}

        def save(kind, image):
            if image.header == message.header:
                received[kind] = image

        raw_sub = self.node.create_subscription(
            Image, namespace + '/unet/raw_segmentation_mask',
            lambda image: save('raw', image), 10)
        color_sub = self.node.create_subscription(
            Image, namespace + '/unet/colored_segmentation_mask',
            lambda image: save('color', image), 10)
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and len(received) != 2:
                publisher.publish(message)
                rclpy.spin_once(self.node, timeout_sec=0.1)
            self.assertEqual(set(received), {'raw', 'color'}, 'Missing decoder output')
            raw, color = received['raw'], received['color']
            for image in (raw, color):
                self.assertEqual((image.height, image.width), (2, 3))
                self.assertEqual(image.header, message.header)
                self.assertEqual(image.is_bigendian, 0)
            self.assertEqual((raw.encoding, raw.step), ('mono8', 3))
            self.assertEqual((color.encoding, color.step), (encoding, 9))
            np.testing.assert_array_equal(
                np.frombuffer(raw.data, dtype=np.uint8).reshape(2, 3), expected)
            palette = np.array([
                [0x12, 0x34, 0x56], [0x78, 0x9A, 0xBC], [0xDE, 0xF0, 0x12],
            ], dtype=np.uint8)
            expected_color = palette[expected]
            if encoding == 'bgr8':
                expected_color = expected_color[..., ::-1]
            np.testing.assert_array_equal(
                np.frombuffer(color.data, dtype=np.uint8).reshape(2, 3, 3), expected_color)
        finally:
            self.node.destroy_subscription(raw_sub)
            self.node.destroy_subscription(color_sub)
            self.node.destroy_publisher(publisher)

from __future__ import annotations

import time

import pyrealsense2 as rs


COLOR_WIDTH = 640
COLOR_HEIGHT = 480
COLOR_FPS = 30


def device_info(dev: rs.device, key: rs.camera_info) -> str:
    if dev.supports(key):
        return dev.get_info(key)
    return "unknown"


def stream_name(stream: rs.stream) -> str:
    if stream == rs.stream.color:
        return "color"
    if stream == rs.stream.depth:
        return "depth"
    return str(stream)


def list_devices() -> list[rs.device]:
    ctx = rs.context()
    devices = list(ctx.query_devices())
    print(f"devices: {len(devices)}")
    for i, dev in enumerate(devices):
        name = device_info(dev, rs.camera_info.name)
        serial = device_info(dev, rs.camera_info.serial_number)
        firmware = device_info(dev, rs.camera_info.firmware_version)
        usb_type = device_info(dev, rs.camera_info.usb_type_descriptor)
        print(f"[{i}] {name} serial={serial} firmware={firmware} usb={usb_type}")
        for sensor in dev.query_sensors():
            sensor_name = sensor.get_info(rs.camera_info.name)
            profiles_by_stream = {rs.stream.color: [], rs.stream.depth: []}
            for profile in sensor.get_stream_profiles():
                try:
                    video = profile.as_video_stream_profile()
                except RuntimeError:
                    continue
                if profile.stream_type() in profiles_by_stream:
                    profiles_by_stream[profile.stream_type()].append(
                        (
                            video.width(),
                            video.height(),
                            profile.fps(),
                            str(profile.format()),
                        )
                    )
            for stream, profiles in profiles_by_stream.items():
                if profiles:
                    print(f"  {sensor_name} {stream_name(stream)} profiles:")
                    for profile in sorted(set(profiles)):
                        print(f"    {profile}")
    return devices


def start_pipeline(
    serial: str,
    stream: rs.stream,
    width: int,
    height: int,
    fmt: rs.format,
    fps: int,
) -> rs.pipeline:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(
        stream,
        width,
        height,
        fmt,
        fps,
    )
    pipeline.start(config)
    return pipeline


def count_frames(pipeline: rs.pipeline, stream: rs.stream, seconds: float) -> int:
    count = 0
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        ok, frames = pipeline.try_wait_for_frames(100)
        if ok and frames.first_or_default(stream):
            count += 1
    return count


def test_single_device(dev: rs.device) -> None:
    name = dev.get_info(rs.camera_info.name)
    serial = dev.get_info(rs.camera_info.serial_number)
    print(f"\nSingle-camera test: {name} serial={serial}")
    pipeline = None
    try:
        pipeline = start_pipeline(serial, rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, COLOR_FPS)
        count = count_frames(pipeline, rs.stream.color, 5.0)
        print(f"  color frames in 5s: {count}")
    except Exception as exc:
        print(f"  COLOR ERROR: {exc!r}")
    finally:
        if pipeline is not None:
            pipeline.stop()

    pipeline = None
    try:
        pipeline = start_pipeline(serial, rs.stream.depth, 640, 480, rs.format.z16, 30)
        count = count_frames(pipeline, rs.stream.depth, 5.0)
        print(f"  depth frames in 5s: {count}")
    except Exception as exc:
        print(f"  DEPTH ERROR: {exc!r}")
    finally:
        if pipeline is not None:
            pipeline.stop()


def test_dual_device(devices: list[rs.device]) -> None:
    print("\nDual-camera test")
    pipelines = []
    try:
        for dev in devices:
            serial = dev.get_info(rs.camera_info.serial_number)
            name = dev.get_info(rs.camera_info.name)
            print(f"  starting {name} serial={serial}")
            pipeline = start_pipeline(
                serial,
                rs.stream.color,
                COLOR_WIDTH,
                COLOR_HEIGHT,
                rs.format.bgr8,
                COLOR_FPS,
            )
            pipelines.append((name, serial, pipeline))

        counts = {serial: 0 for _, serial, _ in pipelines}
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            for _, serial, pipeline in pipelines:
                ok, frames = pipeline.try_wait_for_frames(100)
                if ok and frames.first_or_default(rs.stream.color):
                    counts[serial] += 1

        for name, serial, _ in pipelines:
            print(f"  {name} serial={serial}: color frames in 5s: {counts[serial]}")
    except Exception as exc:
        print(f"  ERROR: {exc!r}")
    finally:
        for _, _, pipeline in pipelines:
            pipeline.stop()


def main() -> None:
    devices = list_devices()
    for dev in devices:
        test_single_device(dev)
    if len(devices) >= 2:
        test_dual_device(devices)


if __name__ == "__main__":
    main()

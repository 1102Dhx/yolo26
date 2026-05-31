import streamlit as st
import tempfile
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import requests
from io import BytesIO
import time
import threading
from collections import deque
import queue
from ai_voice import AIVoiceAnnouncer, AIVoiceUI

st.set_page_config(
    page_title="YOLO26 目标检测系统",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ... existing code ...



@st.cache_resource
def load_model(model_path):
    """加载YOLO模型（缓存）"""
    return YOLO(model_path)


def process_image(model, image, conf_threshold, iou_threshold):
    """处理单张图片"""
    img_array = np.array(image)
    results = model.predict(
        source=img_array,
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False
    )

    annotated_img = results[0].plot()
    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

    return annotated_img, results[0]


def process_video(model, video_file, conf_threshold, iou_threshold):
    """处理视频文件"""
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(video_file.read())
    tfile.close()

    cap = cv2.VideoCapture(tfile.name)

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_temp = tempfile.NamedTemporaryFile(delete=False, suffix='.avi')
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_temp.name, fourcc, fps, (width, height))

    frame_count = 0
    progress_bar = st.progress(0)
    status_text = st.empty()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(
            source=frame,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False
        )

        annotated_frame = results[0].plot()
        out.write(annotated_frame)

        frame_count += 1
        if frame_count % 10 == 0:
            progress_bar.progress(min(frame_count / 100, 1.0))
            status_text.text(f"处理中... {frame_count} 帧")

    cap.release()
    out.release()
    progress_bar.progress(1.0)
    status_text.text("✅ 视频处理完成！")

    return output_temp.name


class IPCameraRealTimeDetector:
    """IP摄像头实时检测器（无限制高性能版）"""

    def __init__(self, ip_url, model, conf_threshold, iou_threshold, skip_frames=0):
        self.ip_url = ip_url
        self.model = model
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.skip_frames = skip_frames
        self.is_running = False
        self.latest_result = None
        self.fps = 0
        self.frame_count = 0
        self.processed_count = 0
        self.start_time = None

        # 多线程相关
        self.frame_queue = queue.Queue(maxsize=5)
        self.result_queue = queue.Queue(maxsize=3)

        # 性能监控
        self.frame_times = deque(maxlen=60)

    def get_camera_stream(self):
        """获取IP摄像头视频流"""
        urls_to_try = [
            self.ip_url if self.ip_url.endswith('/video') else f"{self.ip_url}/video",
            self.ip_url,
            f"{self.ip_url}/stream",
            f"{self.ip_url}/mjpeg",
        ]

        for url in urls_to_try:
            try:
                print(f"Trying to connect to: {url}")
                cap = cv2.VideoCapture(url)
                if cap.isOpened():
                    success_count = 0
                    for i in range(10):
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            success_count += 1
                            print(f"Frame {i + 1} read successfully")

                    if success_count >= 3:
                        print(f"Successfully connected to: {url}")
                        cap.release()
                        cap = cv2.VideoCapture(url)
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        return cap, url

                    cap.release()
            except Exception as e:
                print(f"Failed to connect to {url}: {e}")
                continue

        return None, None

    def frame_capture_thread(self, cap):
        """帧捕获线程"""
        frame_index = 0
        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                continue

            frame_index += 1
            if frame_index % (self.skip_frames + 1) != 0:
                continue

            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except:
                    pass

            self.frame_queue.put((frame, frame_index))

    def detection_worker(self):
        """检测工作线程"""
        while self.is_running:
            try:
                frame, frame_index = self.frame_queue.get(timeout=0.01)

                results = self.model.predict(
                    source=frame,
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    verbose=False
                )

                annotated = results[0].plot()
                result_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                current_time = time.time()
                self.frame_times.append(current_time)
                self.processed_count += 1

                if self.result_queue.full():
                    try:
                        self.result_queue.get_nowait()
                    except:
                        pass

                self.result_queue.put((result_rgb, frame_index))

            except queue.Empty:
                continue
            except Exception as e:
                if self.is_running:
                    print(f"Detection error: {e}")
                break

    def calculate_fps(self):
        """计算实时FPS"""
        if len(self.frame_times) < 2:
            return 0

        elapsed = self.frame_times[-1] - self.frame_times[0]
        if elapsed > 0:
            return len(self.frame_times) / elapsed
        return 0

    def start_detection(self, placeholder, status_text, progress_bar):
        """开始实时检测"""
        self.is_running = True
        self.frame_count = 0
        self.processed_count = 0
        self.start_time = time.time()
        self.frame_times.clear()

        cap, successful_url = self.get_camera_stream()

        if cap is None:
            status_text.error("❌ 无法连接IP摄像头")
            self.is_running = False
            return

        status_text.success(f"✅ 已连接: {successful_url}")

        capture_thread = threading.Thread(target=self.frame_capture_thread, args=(cap,), daemon=True)
        capture_thread.start()

        detection_thread = threading.Thread(target=self.detection_worker, daemon=True)
        detection_thread.start()

        last_display_time = 0
        min_display_interval = 0.033

        try:
            while self.is_running:
                current_time = time.time()

                try:
                    result_rgb, frame_index = self.result_queue.get(timeout=0.01)
                    self.latest_result = result_rgb
                    self.frame_count = frame_index
                except queue.Empty:
                    pass

                if self.latest_result is not None and (current_time - last_display_time) >= min_display_interval:
                    placeholder.image(self.latest_result, use_container_width=True)
                    last_display_time = current_time

                    current_fps = self.calculate_fps()
                    if current_fps > 0:
                        self.fps = current_fps

                    status_text.info(f"🔴 实时检测中 | FPS: {self.fps:.1f}")
                    progress_bar.progress(1.0)

                time.sleep(0.001)

        except Exception as e:
            status_text.error(f"❌ 检测出错: {str(e)}")
        finally:
            self.is_running = False
            cap.release()

            total_time = time.time() - self.start_time if self.start_time else 0
            avg_fps = self.processed_count / total_time if total_time > 0 else 0
            status_text.warning(f"⚠️ 已停止 | 平均FPS: {avg_fps:.1f}")


def main():
    st.title("🎯 YOLO26 目标检测系统")
    st.markdown("---")

    with st.sidebar:
        st.header("️ 配置参数")

        model_path = st.selectbox(
            "选择模型",
            ["best.pt", "yolo26n.pt"],
            index=0
        )

        conf_threshold = st.slider(
            "置信度阈值",
            min_value=0.0,
            max_value=1.0,
            value=0.25,
            step=0.01
        )

        iou_threshold = st.slider(
            "IoU 阈值",
            min_value=0.0,
            max_value=1.0,
            value=0.45,
            step=0.01
        )

        enable_ai_voice = AIVoiceUI.render_sidebar(st, st.session_state)

    try:
        model = load_model(model_path)
        st.success(f"✅ 模型加载成功: {model_path}")
    except Exception as e:
        st.error(f"❌ 模型加载失败: {str(e)}")
        return

    tab1, tab2, tab3, tab4 = st.tabs(["📷 图片检测", "🎥 视频检测", "📹 本地摄像头", "🌐 IP摄像头"])

    with tab1:
        st.header("图片目标检测")
        uploaded_file = st.file_uploader("上传图片", type=['jpg', 'jpeg', 'png', 'bmp'])

        if uploaded_file is not None:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("原始图片")
                image = Image.open(uploaded_file)
                st.image(image, use_container_width=True)

            with col2:
                st.subheader("检测结果")
                with st.spinner("正在检测..."):
                    result_img, result = process_image(model, image, conf_threshold, iou_threshold)
                    st.image(result_img, use_container_width=True)

            st.markdown("---")
            st.subheader("📊 检测信息")

            boxes = result.boxes
            if len(boxes) > 0:
                num_detections = len(boxes)
                st.metric("检测到的目标数量", num_detections)

                classes = boxes.cls.cpu().numpy()
                confidences = boxes.conf.cpu().numpy()
                class_names = model.names

                print(f"\n🔍 [DEBUG] ========== 猫图片检测开始 ==========")
                print(f"🔍 [DEBUG] 检测到 {len(boxes)} 个目标")
                print(f"🔍 [DEBUG] 类别IDs: {classes}")
                print(f"🔍 [DEBUG] 类别名称: {[class_names[int(c)] for c in classes]}")
                print(f"🔍 [DEBUG] enable_ai_voice: {enable_ai_voice}")
                print(f"🔍 [DEBUG] 'announcer' in st.session_state: {'announcer' in st.session_state}")
                if 'announcer' in st.session_state:
                    print(f"🔍 [DEBUG] announcer对象: {st.session_state.announcer}")
                    print(f"🔍 [DEBUG] is_speaking: {st.session_state.announcer.is_speaking}")

                detection_data = []
                for i, (cls, conf) in enumerate(zip(classes, confidences)):
                    detection_data.append({
                        "编号": i + 1,
                        "类别": class_names[int(cls)],
                        "置信度": f"{conf:.4f}"
                    })

                import pandas as pd
                df = pd.DataFrame(detection_data)
                st.dataframe(df, use_container_width=True)

                print(
                    f"🔍 [DEBUG] 准备检查条件: enable_ai_voice={enable_ai_voice}, has_announcer={'announcer' in st.session_state}")

                if enable_ai_voice and 'announcer' in st.session_state:
                    print(f"✅ [DEBUG] 条件满足！准备生成AI解说...")
                    description = st.session_state.announcer.generate_description(classes, class_names)
                    print(f"✅ [DEBUG] 生成的描述: {description}")
                    AIVoiceUI.render_description_box(st, description)

                    # 添加语音播报（使用两个不同的API密钥）
                    if description:
                        print(f"🎙️ 图片检测 - 准备播报: {description}")
                        st.session_state.announcer.announce(
                            classes,
                            class_names,
                            st.session_state.get('qianfan_api_key', ''),
                            st.session_state.get('baidu_api_key', ''),
                            st.session_state.get('baidu_secret_key', ''),
                            0,
                            use_llm=True
                        )
                else:
                    print(f"❌ [DEBUG] 条件不满足！")
                    if not enable_ai_voice:
                        print(f"  → enable_ai_voice = False")
                    if 'announcer' not in st.session_state:
                        print(f"  → 'announcer' not in st.session_state")

                print(f"🔍 [DEBUG] ========== 检测结束 ==========\n")


            else:
                st.warning("未检测到任何目标")

    with tab2:
        st.header("视频目标检测")
        video_file = st.file_uploader("上传视频", type=['mp4', 'avi', 'mov', 'mkv'])

        if video_file is not None:
            st.video(video_file)

            if st.button("开始处理视频", type="primary"):
                with st.spinner("正在处理视频..."):
                    output_path = process_video(model, video_file, conf_threshold, iou_threshold)
                    st.success("✅ 视频处理完成！")

                    with open(output_path, 'rb') as f:
                        video_bytes = f.read()
                    st.video(video_bytes)

                    st.download_button(
                        label="📥 下载处理后的视频",
                        data=video_bytes,
                        file_name="result_video.avi",
                        mime="video/avi"
                    )

    with tab3:
        st.header("本地摄像头检测")
        stframe = st.camera_input("打开摄像头")

        if stframe is not None:
            image = Image.open(stframe)
            result_img, result = process_image(model, image, conf_threshold, iou_threshold)
            st.image(result_img, use_container_width=True)

    with tab4:
        st.header("🌐 IP摄像头实时检测")

        with st.sidebar:
            st.subheader("📡 IP摄像头设置")
            ip_camera_url = st.text_input(
                "IP摄像头地址",
                value="http://10.216.182.40:8080/video"
            )

            if st.button("🔍 测试连接"):
                with st.spinner("测试中..."):
                    test_cap = cv2.VideoCapture(ip_camera_url)
                    if test_cap.isOpened():
                        ret, frame = test_cap.read()
                        test_cap.release()
                        if ret:
                            st.success("✅ 连接成功！")
                            st.image(frame, channels="BGR")
                        else:
                            st.error("❌ 无法读取帧")
                    else:
                        st.error("❌ 无法连接")

            ip_conf = st.slider("检测置信度", 0.0, 1.0, 0.25, 0.01)
            skip_frames = st.slider("跳帧数", 0, 3, 0, 1)

        if 'detector' not in st.session_state:
            st.session_state.detector = None
        if 'is_detecting' not in st.session_state:
            st.session_state.is_detecting = False
        if 'last_announce_time' not in st.session_state:
            st.session_state.last_announce_time = 0

        col1, col2 = st.columns(2)

        with col1:
            if st.button("▶️ 开始检测", type="primary", disabled=st.session_state.is_detecting):
                st.session_state.is_detecting = True
                detector = IPCameraRealTimeDetector(
                    ip_camera_url, model, ip_conf, iou_threshold,
                    skip_frames=skip_frames
                )
                st.session_state.detector = detector
                st.rerun()

        with col2:
            if st.button("⏹️ 停止", disabled=not st.session_state.is_detecting):
                if st.session_state.detector:
                    st.session_state.detector.is_running = False
                st.session_state.is_detecting = False
                st.rerun()

        placeholder = st.empty()
        status_text = st.empty()
        progress_bar = st.progress(0)

        ai_description_box = st.empty()

        if st.session_state.is_detecting and st.session_state.detector:
            detector = st.session_state.detector
            last_announce_time = 0
            announce_interval = st.session_state.get('voice_interval', 10) if enable_ai_voice else 999

            detector.is_running = True
            detector.frame_count = 0
            detector.processed_count = 0
            detector.start_time = time.time()
            detector.frame_times.clear()

            cap, successful_url = detector.get_camera_stream()

            if cap is None:
                status_text.error("❌ 无法连接IP摄像头")
                st.session_state.is_detecting = False
            else:
                status_text.success(f"✅ 已连接: {successful_url}")

                capture_thread = threading.Thread(target=detector.frame_capture_thread, args=(cap,), daemon=True)
                capture_thread.start()

                detection_thread = threading.Thread(target=detector.detection_worker, daemon=True)
                detection_thread.start()

                last_display_time = 0
                min_display_interval = 0.033
                last_description = ""

                try:
                    while detector.is_running:
                        current_time = time.time()

                        try:
                            result_rgb, frame_index = detector.result_queue.get(timeout=0.01)
                            detector.latest_result = result_rgb
                            detector.frame_count = frame_index
                        except queue.Empty:
                            pass

                        if detector.latest_result is not None and (
                                current_time - last_display_time) >= min_display_interval:
                            placeholder.image(detector.latest_result, use_container_width=True)
                            last_display_time = current_time

                            current_fps = detector.calculate_fps()
                            if current_fps > 0:
                                detector.fps = current_fps

                            status_text.info(f"🔴 实时检测中 | FPS: {detector.fps:.1f}")
                            progress_bar.progress(1.0)

                            if enable_ai_voice and 'announcer' in st.session_state:
                                try:
                                    results = model.predict(
                                        source=detector.latest_result,
                                        conf=ip_conf,
                                        verbose=False
                                    )
                                    classes = results[0].boxes.cls.cpu().numpy()
                                    description = st.session_state.announcer.generate_description(
                                        classes, model.names
                                    )

                                    if description and description != last_description:
                                        AIVoiceUI.render_description_box(st, description)
                                        last_description = description

                                        st.session_state.announcer.announce(
                                            classes,
                                            model.names,
                                            st.session_state.get('qianfan_api_key', ''),  # 文心千帆API Key
                                            st.session_state.get('baidu_api_key', ''),  # 百度AI API Key
                                            st.session_state.get('baidu_secret_key', ''),  # 百度AI Secret Key
                                            announce_interval,
                                            use_llm=True  # 启用AI详细介绍
                                        )

                                except:
                                    pass

                        time.sleep(0.001)

                except Exception as e:
                    status_text.error(f"❌ 检测出错: {str(e)}")
                finally:
                    detector.is_running = False
                    cap.release()

                    total_time = time.time() - detector.start_time if detector.start_time else 0
                    avg_fps = detector.processed_count / total_time if total_time > 0 else 0
                    status_text.warning(f"⚠️ 已停止 | 平均FPS: {avg_fps:.1f}")

    st.markdown("---")
    st.markdown("Powered by YOLO26 & Streamlit")


if __name__ == "__main__":
    main()

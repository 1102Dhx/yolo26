"""
AI语音解说模块
功能：目标检测结果的智能语音播报
"""

import requests
from io import BytesIO
import time
import threading
import queue
import pygame
import json


class AIVoiceAnnouncer:
    """AI语音解说器"""

    def __init__(self):
        self.is_speaking = False
        self.last_announcement = ""
        self.announcement_queue = queue.Queue(maxsize=1)
        self.last_announce_time = 0
        self.llm_cache = {}  # 缓存AI生成的介绍，避免重复调用

    def generate_description(self, detections, model_names):
        """
        生成目标描述文本

        Args:
            detections: 检测到的类别数组
            model_names: 模型类别名称字典

        Returns:
            str: 描述文本
        """
        # 修复：正确处理numpy数组的空值判断
        if detections is None or len(detections) == 0:
            return ""

        # 统计目标数量
        class_counts = {}
        for cls in detections:
            class_name = model_names[int(cls)]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

        # 生成描述
        descriptions = []
        for class_name, count in class_counts.items():
            if count > 1:
                descriptions.append(f"{count}个{class_name}")
            else:
                descriptions.append(f"1个{class_name}")

        if descriptions:
            return "画面中检测到" + "、".join(descriptions)
        return ""

    def get_ai_introduction(self, object_name, qianfan_api_key, intro_index=0):
        """
        调用百度文心一言获取物体详细介绍

        Args:
            object_name: 物体名称（英文或中文）
            qianfan_api_key: 文心千帆API Key
            intro_index: 介绍索引，用于生成不同的介绍内容

        Returns:
            str: AI生成的详细介绍
        """
        # 中英文映射表，让AI用中文介绍（支持多种输入形式）
        name_mapping = {
            'ultraman': '奥特曼',
            '奥特曼': '奥特曼',
            'cat': '猫咪',
            '猫咪': '猫咪',
            '猫': '猫咪',
            'minions': '小黄人',
            '小黄人': '小黄人',
            'mickey': '米奇老鼠',
            '米奇': '米奇老鼠',
            '米奇老鼠': '米奇老鼠'
        }

        # 尝试直接查找，如果找不到再转小写查找
        chinese_name = name_mapping.get(object_name, None)
        if chinese_name is None:
            chinese_name = name_mapping.get(object_name.lower(), object_name)

        # 不同的介绍风格和要求（扩展为多个维度）
        intro_styles = [
            "请从以下多个角度详细介绍",
            "请全面深入地介绍",
            "请从科普和文化角度详细解析",
            "请用生动有趣的方式全方位介绍"
        ]

        # 选择不同的介绍角度
        style = intro_styles[intro_index % len(intro_styles)]

        # 检查缓存（使用不同的key来允许不同版本的介绍）
        cache_key = f"{object_name}_v{intro_index}"
        if cache_key in self.llm_cache:
            print(f"使用缓存的AI介绍: {cache_key}")
            return self.llm_cache[cache_key]

        try:
            # 文心千帆的API Key需要作为Bearer token使用
            access_token = qianfan_api_key
            print(f"使用文心千帆API Key: {access_token[:30]}...")

            # 构建更丰富的对话提示 - 从多个维度展开
            prompt = f"""{style}{chinese_name}，请从以下几个方面进行详细介绍：

1. 基本定义：它是什么？来自哪里？有什么身份或地位？

2. 外观特征：它的典型外貌是什么样的？有哪些标志性特点？

3. 历史背景：它是如何诞生的？有什么发展历程或经典故事？

4. 能力特点：它有什么特殊能力、技能或功能？

5. 文化影响：它在流行文化中有什么地位？对人们有什么影响？

6. 趣味知识：关于它有哪些鲜为人知的有趣事实或冷知识？

7. 社会意义：它在现代社会中扮演什么角色？有什么象征意义？

要求：
- 用中文回答
- 语言生动有趣，通俗易懂
- 每个方面都要详细展开，内容充实
- 总字数控制在200-300字之间
- 不要使用markdown格式和特殊符号
- 避免使用"首先"、"其次"等词汇
- 内容要准确且有教育意义"""

            # 使用文心千帆的正确API端点
            url = "https://qianfan.baidubce.com/v2/chat/completions"

            payload = {
                "model": "ernie-4.0-8k",
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": min(0.8 + intro_index * 0.05, 1.9),
                "max_tokens": 500
            }

            headers = {
                'Content-Type': 'application/json',
                'Authorization': f'Bearer {access_token}'
            }

            print(f"调用文心千帆API: {url}")
            response = requests.post(url, headers=headers, data=json.dumps(payload))

            print(f"API响应状态码: {response.status_code}")
            if response.status_code != 200:
                print(f"API响应内容: {response.text[:300]}")

            if response.status_code == 200:
                result = response.json()
                choices = result.get("choices", [])
                if choices:
                    introduction = choices[0].get("message", {}).get("content", "")

                    if introduction:
                        self.llm_cache[cache_key] = introduction
                        print(f"AI介绍成功: {introduction[:80]}...")

                    return introduction
                else:
                    print(f"文心千帆返回空结果: {result}")
                    return None
            else:
                print(f"文心千帆API调用失败: {response.status_code}")
                print(f"错误详情: {response.text}")
                return None

        except Exception as e:
            print(f"调用AI失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def text_to_speech_baidu(self, text, api_key, secret_key):
        """
        使用百度TTS将文字转为语音

        Args:
            text: 要转换的文本
            api_key: 百度API Key
            secret_key: 百度Secret Key

        Returns:
            bytes: 音频数据
        """
        try:
            # 获取access token
            token_url = "https://aip.baidubce.com/oauth/2.0/token"
            token_params = {
                "grant_type": "client_credentials",
                "client_id": api_key,
                "client_secret": secret_key
            }
            token_response = requests.post(token_url, params=token_params)
            access_token = token_response.json().get("access_token")

            if not access_token:
                print("获取token失败")
                return None

            # URL编码文本
            from urllib.parse import quote
            encoded_text = quote(text, safe='')

            # 调用TTS接口
            tts_url = f"https://tsn.baidu.com/text2audio?tex={encoded_text}&tok={access_token}&cuid=web_app&ctp=1&lan=zh&per=0&spd=5&pit=5&vol=5"
            audio_response = requests.get(tts_url)

            if audio_response.status_code == 200:
                # 检查返回的是音频还是错误信息
                content_type = audio_response.headers.get('Content-Type', '')
                if 'audio' in content_type or len(audio_response.content) > 1000:
                    return audio_response.content
                else:
                    print(f"TTS返回错误: {audio_response.text}")
                    return None
            return None
        except Exception as e:
            print(f"TTS错误: {e}")
            return None

    def play_audio(self, audio_data):
        """
        播放音频

        Args:
            audio_data: 音频数据（bytes）
        """
        try:
            print(f"开始初始化pygame mixer...")
            pygame.mixer.init(frequency=16000, size=-16, channels=1)
            print("pygame mixer初始化成功")

            print(f"开始加载音频，大小: {len(audio_data)}字节")
            pygame.mixer.music.load(BytesIO(audio_data))
            print("音频加载成功")

            print("开始播放音频...")
            pygame.mixer.music.play()

            # 等待播放完成
            clock = pygame.time.Clock()
            while pygame.mixer.music.get_busy():
                clock.tick(10)

            print("✅ 音频播放完毕")
            pygame.mixer.music.stop()
            pygame.mixer.quit()
            print("pygame mixer已关闭")
        except Exception as e:
            print(f"播放错误: {e}")
            import traceback
            traceback.print_exc()

    def announce(self, detections, model_names, qianfan_api_key, baidu_api_key, baidu_secret_key, interval=10,
                 use_llm=True):
        """
        播报检测结果

        Args:
            detections: 检测到的类别数组
            model_names: 模型类别名称字典
            qianfan_api_key: 文心千帆API Key（用于生成介绍）
            baidu_api_key: 百度AI API Key（用于语音合成）
            baidu_secret_key: 百度AI Secret Key（用于语音合成）
            interval: 播报间隔（秒）
            use_llm: 是否使用大语言模型生成详细介绍
        """
        print(f"🎙️ announce被调用:")
        print(f"  - is_speaking: {self.is_speaking}")
        print(f"  - detections: {detections}")
        print(f"  - qianfan_api_key长度: {len(qianfan_api_key) if qianfan_api_key else 0}")
        print(f"  - baidu_api_key长度: {len(baidu_api_key) if baidu_api_key else 0}")
        print(f"  - use_llm: {use_llm}")

        # 检查是否需要播报
        if self.is_speaking:
            print("⚠️ 正在播报中，跳过")
            return

        current_time = time.time()
        time_since_last = current_time - self.last_announce_time
        print(f"  - 距离上次播报: {time_since_last:.1f}秒")

        if time_since_last < interval:
            print(f"⚠️ 间隔未到({time_since_last:.1f}<{interval}秒)，跳过")
            return

        description = self.generate_description(detections, model_names)
        print(f"  - 生成的描述: {description}")

        if not description:
            print(" 描述为空，跳过")
            return

        # 允许重复播报相同的描述（移除与上次相同的检查）
        self.last_announcement = description
        self.last_announce_time = current_time
        self.is_speaking = True

        # 异步播报
        def speak():
            try:
                print(f"🎙️ 开始播报线程: {description}")

                # 如果启用LLM，为每个物体生成AI介绍
                final_text = description
                if use_llm:
                    # 获取所有唯一的目标类别
                    unique_classes = list(set([int(d) for d in detections]))
                    print(f" 检测到{len(unique_classes)}种物体，开始生成AI介绍...")

                    introductions = []
                    for idx, cls_id in enumerate(unique_classes):
                        object_name = model_names[cls_id]
                        print(f"  [{idx + 1}/{len(unique_classes)}] 调用文心千帆获取{object_name}的介绍...")

                        # 为每个物体生成不同的介绍（使用时间戳确保每次都不同）
                        import random
                        random_index = random.randint(0, 100) + idx
                        ai_intro = self.get_ai_introduction(object_name, qianfan_api_key, intro_index=random_index)
                        if ai_intro:
                            introductions.append(ai_intro)
                            print(f"  ✅ {object_name}: {ai_intro[:30]}...")
                        else:
                            print(f"  ⚠️ {object_name} AI介绍失败")

                    # 合并所有介绍
                    if introductions:
                        final_text = f"{description}。"
                        for i, intro in enumerate(introductions):
                            if len(introductions) == 1:
                                final_text += intro
                            else:
                                final_text += f"关于{model_names[unique_classes[i]]}，{intro}"
                                if i < len(introductions) - 1:
                                    final_text += "。"
                        print(f"✅ 合并后的AI介绍: {final_text[:80]}...")
                    else:
                        print(" 所有AI介绍都失败，使用默认描述")

                print(f" 调用百度AI语音合成...")
                audio_data = self.text_to_speech_baidu(final_text, baidu_api_key, baidu_secret_key)
                if audio_data:
                    print(f"✅ 获取音频成功，长度: {len(audio_data)}字节")
                    self.play_audio(audio_data)
                    print("✅ 音频播放完成")
                else:
                    print("❌ 获取音频失败")
            except Exception as e:
                print(f" 播报线程异常: {e}")
                import traceback
                traceback.print_exc()
            finally:
                self.is_speaking = False
                print("🔊 播报状态已重置")

        threading.Thread(target=speak, daemon=True).start()


class AIVoiceUI:
    """AI语音解说UI组件"""

    @staticmethod
    def render_sidebar(st, session_state):
        """
        在侧边栏渲染AI语音配置

        Args:
            st: Streamlit对象
            session_state: Streamlit会话状态
        """
        st.markdown("---")
        st.subheader("🎙️ AI语音解说")

        enable_ai_voice = st.checkbox("启用AI语音解说", value=False)

        if enable_ai_voice:
            # 文心千帆API Key（用于生成介绍）
            qianfan_api_key = st.text_input(
                "文心千帆 API Key",
                type="password",
                help="在百度千帆平台创建应用获取",
                key="qianfan_api_key"
            )

            # 百度AI密钥（用于语音合成）
            baidu_api_key = st.text_input(
                "百度AI API Key",
                type="password",
                help="在百度AI开放平台申请（语音合成）",
                key="baidu_api_key"
            )
            baidu_secret_key = st.text_input(
                "百度AI Secret Key",
                type="password",
                help="在百度AI开放平台申请（语音合成）",
                key="baidu_secret_key"
            )

            voice_interval = st.slider(
                "解说间隔（秒）",
                min_value=3,
                max_value=30,
                value=10,
                step=1,
                help="每隔多少秒播报一次",
                key="voice_interval"
            )

            if qianfan_api_key and baidu_api_key and baidu_secret_key:
                if 'announcer' not in session_state:
                    session_state.announcer = AIVoiceAnnouncer()
                    st.success("✅ AI解说器已初始化")
            else:
                st.warning("请输入完整的API密钥")

        return enable_ai_voice

    @staticmethod
    def render_description_box(st, description):
        """
        渲染AI解说文本显示框

        Args:
            st: Streamlit对象
            description: 解说文本
        """
        if description:
            st.info(f"🎙️ AI解说: {description}")

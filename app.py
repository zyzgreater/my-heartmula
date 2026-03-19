# -*- coding: utf-8 -*-
"""
HeartMuLa 歌曲生成 Gradio 服务端 (new_app.py)

功能：
1. 启动时自动检查并准备环境（克隆代码、安装依赖、下载模型）。
2. 提供 Gradio Web 界面，支持输入歌词和标签。
3. 后台调用命令行生成歌曲并展示结果。

使用方法：
直接运行：python new_app.py
"""

import os
import sys
import time 
import uuid
import json
import random
import subprocess
import gradio as gr
from datetime import datetime
import threading
import gc 
from functools import wraps
from modelscope import snapshot_download

# ================== 1. 环境准备函数 ==================

def setup_environment():
    """
    检查并准备运行环境。
    包括：克隆代码库、安装 Python 依赖、下载预训练模型。
    """
    print("正在检查运行环境...")

    os.system('pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host=mirrors.aliyun.com')

    # 下载模型（如果不存在）
    snapshot_download('HeartMuLa/HeartMuLaGen', local_dir='./ckpt')
    snapshot_download('HeartMuLa/HeartMuLa-oss-3B-happy-new-year', local_dir='./ckpt/HeartMuLa-oss-3B')
    snapshot_download('HeartMuLa/HeartCodec-oss-20260123', local_dir='./ckpt/HeartCodec-oss')
    # modelscope download --model 'HeartMuLa/HeartMuLaGen' --local_dir './ckpt'
    # modelscope download --model 'HeartMuLa/HeartMuLa-oss-3B' --local_dir './ckpt/HeartMuLa-oss-3B'
    # modelscope download --model 'HeartMuLa/HeartCodec-oss' --local_dir './ckpt/HeartCodec-oss'

    print("环境准备就绪！")


# 1. 启动时先配置环境
setup_environment()

sys.path.insert(0, './src')

DEFAULT_LYRICS = '''[前奏]

[主歌]
阳光悄悄爬过地板
我听见门外的车水马龙
咖啡壶开始发出嘶嘶声
这又是如常的一个清晨

[预副歌]
世界不停地旋转
双脚稳稳踩在地面
我在声音中找到了我的节奏

[副歌]
每一天，光明都会回归
每一天，火焰都在燃烧
我们继续在这条街上行走
随着同一个稳定的节拍移动
这就是我们相遇的平凡魔法

[主歌]
时光滴答进入正午
追逐着影子，追逐着月亮
工作结束，灯光变暗
看着城市开始发光

[桥段]
生活并非总是容易，并非总是明亮
有时我们与黑夜搏斗
但我们终将迎来黎明的光

[副歌]
每一天，光明都会回归
每一天，火焰都在燃烧
我们继续在这条街上行走
随着同一个稳定的节拍移动

[尾奏]
又是平凡的一天
每一天都是如此'''

def lyrics_text_replace(lyrics_text):
    replace_dict = {
        "[前奏]": "[Intro]",
        "[主歌]": "[Verse]",
        "[预副歌]":"[Prechorus]",
        "[副歌]":"[Chorus]",
        "[桥段]":"[Bridge]",
        "[尾奏]": "[Outro]"
    }
    for k, v in replace_dict.items():
        lyrics_text = lyrics_text.replace(k, v)
    return lyrics_text

_global_task_lock = threading.Lock()

def single_task_only(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not _global_task_lock.acquire(blocking=False):
            error_msg = "当前已有任务正在运行，因资源有限，请稍后再试。"
            try:
                raise gr.Error(error_msg)
            except NameError:
                raise RuntimeError(error_msg)
        
        try:
            print("开始执行任务")
            return func(*args, **kwargs)
        finally:
            print("任务执行完成释放锁")
            _global_task_lock.release()  # 总是释放
    return wrapper


# 复制当前环境，并添加 PYTHONPATH
PYTHONPATH_ENV = os.environ.copy()
# 将 ./src 的绝对路径加入 PYTHONPATH
project_root = os.path.dirname(os.path.abspath(__file__))  # app.py 所在目录
src_path = os.path.join(project_root, 'src')
PYTHONPATH_ENV['PYTHONPATH'] = src_path + os.pathsep + PYTHONPATH_ENV.get('PYTHONPATH', '')

def check_file_stable(
    file_path: str,
    min_file_size: int = 10240,  # 默认最小文件大小10KB（1024字节）
    check_interval: int = 10,   # 默认检查间隔10秒
    timeout: int = 600          # 默认超时10分钟（600秒）
) -> bool:
    """
    检查文件大小是否稳定且达到最小阈值
    :param file_path: 待检查文件路径
    :param min_file_size: 最小文件大小（字节），默认10KB
    :param check_interval: 检查间隔（秒），默认10秒
    :param timeout: 超时时间（秒），默认10分钟
    :return: 稳定且达标返回True，否则返回False
    """
    start_time = time.time()
    prev_size = -1

    while time.time() - start_time < timeout:
        # 检查文件是否存在
        if not os.path.exists(file_path):
            time.sleep(check_interval)
            continue
        
        # 获取当前文件大小
        curr_size = os.path.getsize(file_path)
        
        # 第一次检查仅记录大小，第二次检查对比
        if prev_size == -1:
            prev_size = curr_size
        else:
            # 两次大小一致且超过最小阈值，返回True
            if curr_size == prev_size and curr_size >= min_file_size:
                return True
            # 大小变化，更新上次大小
            prev_size = curr_size
        
        time.sleep(check_interval)
    
    # 超时或未满足条件，返回False
    print("超时或未满足条件")
    return False

# 2. 歌曲生成函数 (通过命令行调用)
@single_task_only
def generate_song_with_cli(lyrics_text, tags_text, max_duration=240000, topk=50, temperature=1.0, cfg_scale=1.5):
    """
    调用命令行脚本生成歌曲。
    
    参数:
        lyrics_text (str): 用户输入的歌词。
        tags_text (str): 用户输入的标签。
        max_duration (int): 最大音频时长(毫秒)。
        topk (int): Top-k 采样参数。
        temperature (float): 温度参数。
        cfg_scale (float): 分类器自由引导比例。
    
    返回:
        tuple: (生成的音频文件路径, 信息文本)
    """
    # 创建临时文件夹存放输入输出
    os.makedirs("assets", exist_ok=True)
    lyrics_text = lyrics_text_replace(lyrics_text)
    # 1. 写入用户输入的歌词和标签
    lyrics_path = f"assets/lyrics_{uuid.uuid4().hex}.txt"
    tags_path = f"assets/tags_{uuid.uuid4().hex}.txt"
    
    try:
        print(f"开始生成歌曲")
        print(f"使用的标签是：{tags_text}")
        gr.Info("开始生成歌曲")
        with open(lyrics_path, "w", encoding="utf-8") as f:
            f.write(lyrics_text)
            
        with open(tags_path, "w", encoding="utf-8") as f:
            f.write(tags_text)
    except Exception as e:
        return None, f"写入文件失败: {str(e)}"

    # 2. 构建命令行参数
    # 注意：这里调用的是 heartlib/examples/run_music_generation.py
    save_path = f"assets/output_{uuid.uuid4().hex}.mp3"
    model_version = "3B"
    
    cmd = [
        sys.executable,  # 使用当前的 Python 解释器
        "examples/run_music_generation.py",
        "--model_path", "./ckpt",
        "--version", model_version,
        "--lyrics", lyrics_path,
        "--tags", tags_path,
        "--save_path", save_path,
        "--max_audio_length_ms", str(max_duration),
        "--topk", str(topk),
        "--temperature", str(temperature),
        "--cfg_scale", str(cfg_scale),
        "--lazy_load", "true",
        "--mula_device", "cuda",
        "--codec_device", "cuda",
        "--mula_dtype", "float16",
        "--codec_dtype", "float16"
    ]

    print("开始生成歌曲，执行命令：", " ".join(cmd))
    
    # 3. 执行命令行
    try:
        # 重定向输出，实时捕获日志
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True, 
            encoding='utf-8', 
            errors='replace', # 防止编码错误崩溃
            env=PYTHONPATH_ENV
        )
        
        if result.returncode == 0:
            # 检查文件是否生成
            if os.path.exists(save_path) and check_file_stable(save_path):
                # 读取生成的音频文件作为 Gradio 的输出
                # Gradio Audio 组件可以直接读取文件路径
                print(f"歌曲生成完成：{save_path}")
                data = {
                    "歌曲标签": tags_text,
                    "msg": "歌曲生成成功！",
                    "stdout": result.stdout,
                    "歌词": lyrics_text
                }
                return save_path, json.dumps(data, ensure_ascii=False, indent=2)
            else:
                print("错误：文件生成成功但未找到 output.mp3 文件。" + result.stderr)
                return None, "错误：文件生成成功但未找到 output.mp3 文件。\n\n" + result.stderr
        else:
            print(f"生成脚本执行失败，返回码: {result.returncode}\n\n标准错误:\n{result.stderr}\n\n标准输出:\n{result.stdout}")
            return None, f"生成脚本执行失败，返回码: {result.returncode}\n\n标准错误:\n{result.stderr}\n\n标准输出:\n{result.stdout}"
            
    except Exception as e:
        print(f"执行命令时发生异常: {str(e)}")
        return None, f"执行命令时发生异常: {str(e)}"

GLOBAL_TAG_CATEGORIES = {
  "音乐流派/风格": {
    "摇滚": "rock",
    "电子": "electronic",
    "民谣": "folk",
    "乡村": "country",
    "R&B": "R&B",
    "流行": "pop"
  },
  "情绪/氛围": {
    "冥想": "meditation",
    "放松的": "Relaxing",
    "快乐的": "joyful",
    "充满希望的": "hopeful",
    "和平的": "peaceful",
    "宏大的": "epic",
    "柔和的": "soft",
    "明亮的": "bright",
    "有活力的": "energetic",
    "甜美": "Sweet",
    "悲伤的": "Sad"
  },
  "乐器/音色": {
    "鼓机": "drum machine",
    "键盘": "Keyboard",
    "合成器": "synthesizer",
    "鼓": "drums",
    "原声吉他": "acoustic guitar",
    "钢琴": "Piano",
    "弦乐": "Strings",
    "电吉他": "electric guitar"
  },
  "节奏/速度/BPM": {
      "每分钟128拍": "128 BPM",
      "每分钟105拍": "105 BPM",
      "每分钟110拍": "110 bpm",
      "爆炸节拍": "Blast Beats",
      "快速的": "fast"
  },
  "使用场景/用途": {
    "婚礼": "wedding",
    "咖啡馆": "Cafe",
    "游戏": "gaming",
    "锻炼": "workout"
  },
  # "地域/文化/传统": {
  #   # 原始列表中未找到相关标签
  # },
  "人声特征": {
    "男声": "Male Vocal,Male Voice",
    "男中音": "Baritone",
    "男高音": "Tenor",
    "男低音": "Bass",
    "女声": "Female Vocal,Female Voice",
    "女高音": "Soprano",
    "女中音": "Mezzo-Soprano",
    "女低音": "Alto"
  },
  # "语言": {
  #   # 原始列表中未找到相关标签
  # },
  # "年代/时代": {
  #   # 原始列表中未找到相关标签
  # },
  "调性/技术/制作属性": {
    "温暖的": "warm",
    "原声的": "acoustic",
    "电子的": "electronic"
  }
}

PROMPT_LIST = ["soft,pop,Relaxing,Relationship", 'Sad,Regret,electric guitar,drums,Piano,emotional', 'Love,R&B,synthesizer,drum machine,Keyboard,Dating', 'Walking,acoustic guitar,Strings,hope,hopeful', 'self-discovery,electronic,energetic,synthesizer,drum machine', 'Relaxing,pop,Piano,drums,warm', 'electric guitar,drums,synthesizer,Strings,powerful,rock,epic', 'Ballad,Sad,soft,Piano,Strings', 'acoustic guitar,drums,electric guitar,driving,country,Love', 'meditation,faith,acoustic,peaceful', 'Love,Piano,synthesizer,acoustic guitar,Strings,Dating,joyful', 'wedding,Piano,Strings,acoustic guitar,pop,Romantic', 'meditation,peaceful,reflection,warm', 'Heartbreak,Piano,emotional,synthesizer,Ballad,Strings', 'epic,struggle,Keyboard,drum machine,synthesizer,gaming', 'electric guitar,drums,rock,self-discovery,driving', 'acoustic guitar,Piano,faith,wedding,synthesizer,Romantic,Strings', 'Keyboard,Romantic,soft,electric guitar,drum machine,R&B,synthesizer', 'hopeful,clear,country,Longing', 'drum machine,Keyboard,Youthful,synthesizer,energetic,pop', 'Keyboard,Relaxing,Romantic,synthesizer,Relationship', 'emotional,Alone,Sad,electric guitar,drums,Piano', 'Dating,Romantic,R&B,synthesizer,drum machine,Keyboard', 'acoustic guitar,Strings,hope,clear,hopeful', 'energetic,electronic,synthesizer,drum machine,self-discovery', 'warm,reflection,pop,Cafe', 'electric guitar,drums,synthesizer,Strings,powerful,epic,struggle', 'soft,Sad,Ballad,Longing', 'acoustic guitar,drums,electric guitar,Love,country,driving', 'synthesizer,Piano,faith,soft,meditation', 'joyful,Love,pop,Sweet', 'wedding,Relationship,Piano,Strings,acoustic guitar,emotional', 'electronic,synthesizer,drum machine,electric guitar,hope,energetic', 'acoustic guitar,acoustic,Relaxing,warm', 'Love,Youthful,rock,Dating', 'Sad,Alone,Heartbreak,R&B', 'hopeful,bright,folk,acoustic guitar,drums,Keyboard', 'powerful,faith,epic,gaming', 'Relaxing,Walking,pop,soft', 'reflection,Relaxing,acoustic guitar,Strings,country', 'workout,drum machine,synthesizer,pop,self-discovery', 'Strings,meditation,Piano,acoustic guitar,reflection,warm', 'electronic,Keyboard,drum machine,synthesizer,Regret,soft', 'Heartbreak,Strings,Ballad,synthesizer,Piano,Alone', 'powerful,drum machine,gaming,Keyboard,electronic,synthesizer', 'energetic,rock,bright,self-discovery', 'soft,Strings,synthesizer,acoustic guitar,faith,Romantic,Piano', 'R&B,Keyboard,Regret,drum machine,electric guitar,synthesizer,soft', 'hopeful,country,clear,Longing', 'workout,drum machine,pop,synthesizer,Youthful,Keyboard', 'Romantic,soft,Relaxing,pop', 'Sweet,synthesizer,Strings,acoustic guitar,pop,Piano,Dating', 'acoustic,peaceful,warm,acoustic guitar,Strings,Piano', 'emotional,Piano,Strings,Sad,Ballad,synthesizer', 'synthesizer,drum machine,powerful,epic,Keyboard,electronic', 'rock,bright,drums,electric guitar,self-discovery', 'faith,Romantic,folk,wedding', 'Regret,Cafe,R&B,soft', 'Longing,country,Strings,hopeful,acoustic guitar', 'Keyboard,synthesizer,hope,energetic,Youthful,drum machine', 'soft,Relationship,Romantic,Relaxing', 'joyful,Dating,Love,Sweet', 'Strings,meditation,peaceful,Piano,warm,acoustic guitar', 'emotional,Ballad,Heartbreak,Alone', 'electronic,epic,powerful,struggle', 'energetic,drums,driving,rock,electric guitar', 'folk,Piano,Strings,synthesizer,acoustic guitar,Romantic,faith', 'Keyboard,R&B,synthesizer,Cafe,drum machine,Romantic,electric guitar', 'Strings,hopeful,Longing,Walking,acoustic guitar', 'pop,Youthful,energetic,hope', 'Romantic,Relaxing,Keyboard,soft,synthesizer', 'Love,Dating,joyful,Sweet', 'Strings,peaceful,acoustic guitar,warm,acoustic,Piano', 'emotional,Piano,Heartbreak,Sad,Strings,synthesizer', 'struggle,powerful,synthesizer,Keyboard,epic,drum machine', 'electric guitar,rock,driving,bright,drums', 'synthesizer,Strings,Piano,acoustic guitar,folk,soft,faith', 'Cafe,Regret,Keyboard,synthesizer,drum machine,R&B,electric guitar', 'Walking,country,Longing,clear', 'Youthful,workout,hope,energetic']
# 3. Gradio 界面构建
def create_gradio_interface():
    """创建 Gradio 界面"""

    # === 提取类别数据 ===
    genre_choices = list(GLOBAL_TAG_CATEGORIES["音乐流派/风格"].keys())
    mood_choices = list(GLOBAL_TAG_CATEGORIES["情绪/氛围"].keys())
    instrument_choices = list(GLOBAL_TAG_CATEGORIES["乐器/音色"].keys())
    tempo_choices = list(GLOBAL_TAG_CATEGORIES["节奏/速度/BPM"].keys())
    scene_choices = list(GLOBAL_TAG_CATEGORIES["使用场景/用途"].keys())
    # culture_choices = list(GLOBAL_TAG_CATEGORIES["地域/文化/传统"].keys())
    vocal_choices = list(GLOBAL_TAG_CATEGORIES["人声特征"].keys())
    # language_choices = list(GLOBAL_TAG_CATEGORIES["语言"].keys())
    # era_choices = list(GLOBAL_TAG_CATEGORIES["年代/时代"].keys())
    tech_choices = list(GLOBAL_TAG_CATEGORIES["调性/技术/制作属性"].keys())

    with gr.Blocks(title="HeartMuLa 歌曲生成器", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎵 HeartMuLa 歌曲生成服务")
        # gr.Markdown("基于开源的 HeartMuLa 音乐基础模型，输入歌词和标签即可生成音乐。")

        with gr.Row():
            with gr.Column(scale=2):
                #gr.Markdown("### 📝 输入参数")
                
                lyrics_input = gr.Textbox(
                    label="歌词 (Lyrics)",
                    placeholder="请输入歌词，建议使用 [Verse], [Chorus] 等结构标签...",
                    lines=10,
                    value=DEFAULT_LYRICS
                )
                
                # ===== 替换 prompt 为结构化输入 =====
                with gr.Accordion("🎵 音乐标签", open=False):
                    genre_input = gr.CheckboxGroup(genre_choices, label="音乐流派/风格", value=[])
                    mood_input = gr.CheckboxGroup(mood_choices, label="情绪/氛围", value=[])
                    vocal_input = gr.CheckboxGroup(vocal_choices, label="人声特征", value=[])  # 默认纯音乐
                    scene_input = gr.CheckboxGroup(scene_choices, label="使用场景/用途", value=[])
                    instrument_input = gr.CheckboxGroup(instrument_choices, label="乐器/音色", value=[])
                    # culture_input = gr.CheckboxGroup(culture_choices, label="地域/文化/传统", value=[])
                    tech_input = gr.CheckboxGroup(tech_choices, label="调性/技术/制作属性", value=[])
                    # language_input = gr.Radio(language_choices, label="语言", value=None)  # 单选
                    # era_input = gr.Radio(era_choices, label="年代/时代", value=None)
                    tempo_input = gr.Radio(tempo_choices, label="节奏/速度/BPM", value=None)

                tags_input = gr.Textbox(
                    label="标签 (Tags)",
                    placeholder="请输入音乐风格标签，用逗号分隔，例如：happy,piano,romantic",
                    value="pop,happy,piano",
                    info="支持的标签：流派、乐器、情感等，逗号分隔无空格"
                )
                
                # 高级参数（可选）
                with gr.Accordion("高级设置", open=False):
                    max_duration = gr.Slider(minimum=60000, maximum=600000, value=60000, step=1000, label="最大时长 (毫秒)")
                    topk = gr.Slider(minimum=1, maximum=100, value=30, step=1, label="Top-k (采样参数)")
                    temperature = gr.Slider(minimum=0.1, maximum=2.0, value=1.0, step=0.1, label="Temperature (温度)")
                    cfg_scale = gr.Slider(minimum=0.1, maximum=10.0, value=1.0, step=0.1, label="CFG Scale (引导系数)")

                generate_btn = gr.Button("🚀 生成歌曲", variant="primary")
                
            with gr.Column(scale=1):
                gr.Markdown("### 🎧 生成结果")
                audio_output = gr.Audio(label="生成的音乐", type="filepath")
                status_text = gr.Textbox(label="状态/日志", lines=10)

        # ===== 定义 prompt 生成函数 =====
        def build_prompt(
            genre, mood, vocal, scene, instrument, tech, tempo
        ):
            selected_cn = []
            selected_en = []

            def add_from_category(cn_list, category_name):
                for cn in cn_list:
                    en = GLOBAL_TAG_CATEGORIES[category_name][cn]
                    selected_cn.append(cn)
                    selected_en.append(en)

            if genre: add_from_category(genre, "音乐流派/风格")
            if mood: add_from_category(mood, "情绪/氛围")
            if vocal: add_from_category(vocal, "人声特征")
            if scene: add_from_category(scene, "使用场景/用途")
            if instrument: add_from_category(instrument, "乐器/音色")
            # if culture: add_from_category(culture, "地域/文化/传统")
            if tech: add_from_category(tech, "调性/技术/制作属性")
            # if language: selected_en.append(GLOBAL_TAG_CATEGORIES["语言"][language])
            # if era: selected_en.append(GLOBAL_TAG_CATEGORIES["年代/时代"][era])
            if tempo: selected_en.append(GLOBAL_TAG_CATEGORIES["节奏/速度/BPM"][tempo])
            selected_en = [t.strip() for t in selected_en if t and t.strip()]
            if not selected_en:
                random_prompt = random.choice(PROMPT_LIST)
                print(f"随机选择的音乐标签：{random_prompt}")
                gr.Info(f"随机选择的音乐标签：{random_prompt}")
                return random_prompt
            return ",".join(selected_en)

        # ===== 绑定所有输入变化事件 =====
        all_inputs = [
            genre_input, mood_input, vocal_input, scene_input,
            instrument_input, tech_input,
            tempo_input
        ]

        for inp in all_inputs:
            inp.change(
                fn=build_prompt,
                inputs=all_inputs,
                outputs=tags_input
            )

        # 设置按钮点击事件
        generate_btn.click(
            fn=generate_song_with_cli,
            inputs=[lyrics_input, tags_input, max_duration, topk, temperature, cfg_scale],
            outputs=[audio_output, status_text]
        )

        # 初始化时的提示
        gr.Markdown("""
        ### 💡 使用提示
        *   **歌词格式**：支持多语言，建议使用 `[主歌]` , `[副歌]` 等结构标签来定义歌曲结构。
        *   **标签格式**：使用英文逗号分隔，例如 `pop, upbeat, piano`。
        """)

    return demo


# 4. 主程序入口
if __name__ == "__main__":
    
    # 2. 构建界面
    app = create_gradio_interface()
    
    # 3. 启动服务
    print("启动 Gradio 服务...")
    app.launch(
        server_name="0.0.0.0", 
        server_port=7860, 
    )
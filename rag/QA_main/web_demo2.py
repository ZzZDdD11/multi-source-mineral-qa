import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import json
import torch
import streamlit as st
from transformers import AutoModel, AutoTokenizer
from transformers.generation.utils import GenerationConfig


st.set_page_config(page_title="智矿问答助手")
st.title("chatMineral - 智矿问答助手")
# system_info = ('请介绍一下你自己', '我的名字叫智矿助手，拥有广泛的矿物学知识和语言理解能力，可以回答各种矿物问题并提供有用的信息。')
system_info = [{'role': 'user', 'content': '请介绍一下你自己'}, {'role': 'assistant', 'metadata': '', 'content': '我的名字叫智矿助手，拥有广泛的矿物学知识和语言理解能力，可以回答各种矿物问题并提供有用的信息。'}]
model_path = '/home/liuchengjian/QA_system/ChatGLM2-6B/THUDM/chatglm2-6b'
model_path = '/home/liuchengjian/QA_system/Model/chatGLM3'

@st.cache_resource
def init_model():
    history = system_info
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True).cuda()
    return model, tokenizer, history


def clear_chat_history(history): 
    history[::] = system_info
    del st.session_state.messages


def init_chat_history():
    with st.chat_message("assistant", avatar='🤖'):
        st.markdown("您好，我是chatMineral - 智矿助手，很高兴为您服务🥰")

    if "messages" in st.session_state:
        for message in st.session_state.messages:
            avatar = '🧑‍💻' if message["role"] == "user" else '🤖'
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"], unsafe_allow_html=True)
    else:
        st.session_state.messages = []

    return st.session_state.messages


def main(): 
    model, tokenizer, history = init_model() 
    messages = init_chat_history() 
    if prompt := st.chat_input("Shift + Enter 换行, Enter 发送"):
        with st.chat_message("user", avatar='🧑‍💻'):
            st.markdown(prompt, unsafe_allow_html=True) 
        messages.append({"role": "user", "content": prompt})
        print('Prompt:', messages)
        print('History', history)
        # print(f"[user] {prompt}", flush=True)
        with st.chat_message("assistant", avatar='🤖'):
            placeholder = st.empty()
            for response, _ in model.stream_chat(tokenizer, prompt, history):
                placeholder.markdown(response, unsafe_allow_html=True)
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
        l1 = 'https://www.baidu.com/s?ie=utf-8&f=8&rsv_bp=1&tn=62095104_35_oem_dg&wd=石墨的颜色'
        l2 = 'http://www.nimrf.net.cn/kwx/detail/1052'
        response += f'<br><hr>*出处[1]: {l1}* <br> *出处[2]: {l2}*'
        placeholder.markdown(response, unsafe_allow_html=True)
        history.append(_[-1])
        messages.append({"role": "assistant", "content": response})
        # print('history: ', _) 
        print('=='*20)
        # print(json.dumps(messages, ensure_ascii=False), flush=True)
        st.button("清空对话", on_click=clear_chat_history, args=[history])


if __name__ == "__main__":
    main()
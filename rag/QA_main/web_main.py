import os 
import json
import torch
import streamlit as st 
from transformers.generation.utils import GenerationConfig
from chat_mineral import *

st.set_page_config(page_title="智矿问答助手")
st.title("chatMineral - 智矿问答助手")

@st.cache_resource
def init_model(): 
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True).cuda()
    return model, tokenizer, history


def clear_chat_history():  
    del st.session_state.messages


def init_chat_history():
    with st.chat_message("assistant", avatar='🤖'):
        st.markdown("您好，我是chatMineral - 智矿助手，很高兴为您服务🤝")

    if "messages" in st.session_state:
        for message in st.session_state.messages:
            avatar = '🧑‍💻' if message["role"] == "user" else '🤖'
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"], unsafe_allow_html=True)
    else:
        st.session_state.messages = []

    return st.session_state.messages

def main():  
    messages = init_chat_history() 
    if prompt := st.chat_input("Shift + Enter 换行, Enter 发送"):
        with st.chat_message("user", avatar='🧑‍💻'):
            st.markdown(prompt, unsafe_allow_html=True) 
        messages.append({"role": "user", "content": prompt})
        # print('Prompt:', messages)
        # print(f"[user] {prompt}", flush=True)
        with st.chat_message("assistant", avatar='🤖'):
            placeholder = st.empty()
            response, docs = get_answer_api(messages)
            ans = '' 
            for word in response:
                if word.choices[0].delta.content: 
                    ans += word.choices[0].delta.content
                    placeholder.markdown(ans, unsafe_allow_html=True)
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    
        messages.append({"role": "assistant", "content": ans})
        # 打印出处
        i = 0 
        if docs is not None:
            for doc in docs: 
                if 'link' in doc['_source']: 
                    if i == 0:
                        ans += '<br><hr>'
                    link = doc['_source']['link']
                    ans += f'<i>相关链接[{i+1}]: {link}</i><br>'
                    i += 1
        placeholder.markdown(ans, unsafe_allow_html=True) 
        # print('history: ', _) 
        print('=='*20)
        # print(json.dumps(messages, ensure_ascii=False), flush=True)
        st.button("清空对话", on_click=clear_chat_history)


if __name__ == "__main__":
    main()
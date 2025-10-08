import os 
import json
import torch
import streamlit as st 
from transformers.generation.utils import GenerationConfig
from chat_mineral import *

st.set_page_config(page_title="矿言问答助手",  initial_sidebar_state="collapsed")
st.title("MineralGenius - 矿言问答助手")

@st.cache_resource
def init_model(): 
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True).cuda()
    return model, tokenizer, history


def clear_chat_history():  
    del st.session_state.messages


def init_chat_history():
    with st.chat_message("assistant", avatar='🤖'):
        st.markdown("您好，我是MineralGenius - 矿言助手，很高兴为您服务🤝")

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

    # 在侧边栏添加设置框
    # st.sidebar.header("参数设置", expanded=False)
    with st.sidebar.expander("参数设置", expanded=False):
        top_p = st.sidebar.slider("top_p", min_value=0., max_value=1., value=0.7,step=0.1)
        temperature = st.sidebar.slider("temperature", min_value=0., max_value=2.0, value=0.65, step=0.1)
        max_tokens = st.sidebar.slider("max_tokens", min_value=0, max_value=2048, value=1024,step=1)
        repetition_penalty = st.sidebar.slider("repetition_penalty", min_value=1., max_value=2., value=1.1,step=0.1) 

    # 主页面内容

    
    model_config = {
        'top_p': top_p,
        'temperature': temperature,
        'max_tokens':  max_tokens,
        'repetition_penalty': repetition_penalty
    }

    if prompt := st.chat_input("Shift + Enter 换行, Enter 发送"):
        with st.chat_message("user", avatar='🧑‍💻'):
            st.markdown(prompt, unsafe_allow_html=True) 
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("assistant", avatar='🤖'):
            placeholder = st.empty()
            # 调用API时传入设置的参数
            try:
                response, docs = get_answer_api(messages, model_config)
                ans = '' 
                for word in response:
                    if word.choices[0].delta.content: 
                        ans += word.choices[0].delta.content
                        placeholder.markdown(ans, unsafe_allow_html=True)
                        if torch.backends.mps.is_available():
                            torch.mps.empty_cache()
            except Exception as E:
                ans = f'模型API调用失败，报错信息如下:<br>{str(E)}'
                docs = None         
        messages.append({"role": "assistant", "content": ans})
        i = 0 
        if docs is not None:
            for doc in docs: 
                if 'link' in doc['_source']: 
                    if i == 0:
                        ans += '<br><hr>'
                    link = doc['_source']['link']
                    ans += f'<i>相关链接[{i+1}]: {link}</i><br>'
                    i += 1
        ##
        print('='*40)
        print('query:', prompt, '\nans: ', ans)
        print('='*40)
        ##
        placeholder.markdown(ans, unsafe_allow_html=True) 
        st.button("清空对话", on_click=clear_chat_history)

if __name__ == "__main__":
    main()
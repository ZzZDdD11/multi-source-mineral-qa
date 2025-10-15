document.addEventListener('DOMContentLoaded', () => {
    const queryInput = document.getElementById('query-input');
    const sendButton = document.getElementById('send-button');
    const chatBox = document.getElementById('chat-box');
    const modeSelector = document.getElementById('mode-selector');
    const loading = document.getElementById('loading');

    // Load marked library for markdown rendering
    const script = document.createElement('script');
    script.src = 'https://cdn.jsdelivr.net/npm/marked/marked.min.js';
    document.head.appendChild(script);

    sendButton.addEventListener('click', sendMessage);
    queryInput.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            sendMessage();
        }
    });

    function sendMessage() {
        const query = queryInput.value.trim();
        if (!query) return;

        addMessage('user', query);
        queryInput.value = '';
        loading.style.display = 'flex';

        fetch('/api/ask', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                query: query,
                mode: modeSelector.value,
            }),
        })
        .then(response => response.json())
        .then(response => {
            loading.style.display = 'none';
            const result = response;
            if (result.code === 200 && result.data) {
                // 将整个 data 对象传递给 addMessage
                addMessage('bot', result.data);
            } else {
                addMessage('bot', { final_answer: `发生错误: ${result.message || '未知错误'}` });
            }
        })
        .catch(error => {
            loading.style.display = 'none';
            addMessage('bot', { final_answer: `请求失败: ${error.toString()}` });
            console.error('Error:', error);
        });
    }

    function addMessage(sender, data) {
        const messageDiv = document.createElement('div');
        messageDiv.classList.add('message', sender === 'user' ? 'user-message' : 'bot-message');

        let messageHTML;

        if (sender === 'user') {
            messageHTML = `
                <div class="message-content">
                    <p>${data}</p>
                </div>
                <div class="message-icon">🧑</div>
            `;
        } else { // Bot message
            const finalAnswer = data.final_answer ? (window.marked ? window.marked.parse(data.final_answer) : data.final_answer) : '抱歉，我无法回答这个问题。';
            
            let evidenceHTML = '';
            if (data.evidence && data.evidence.length > 0) {
                evidenceHTML = '<div class="evidence-container"><h4>参考依据</h4><ul>';
                data.evidence.forEach(ev => {
                    if (ev.type === 'rag' && ev.retrieved_documents && ev.retrieved_documents.length > 0) {
                        ev.retrieved_documents.forEach(doc => {
                            const score = doc.score ? `(Score: ${doc.score.toFixed(2)})` : '';
                            evidenceHTML += `<li><span class="badge rag">${doc.index}</span> ${doc.page_content.substring(0, 100)}... ${score}</li>`;
                        });
                    }
                    if (ev.type === 'kg' && ev.knowledge_nodes && ev.knowledge_nodes.length > 0) {
                        const nodes = ev.knowledge_nodes.map(n => n.name || n.mineral || n.entity).filter(Boolean);
                        if (nodes.length > 0) {
                            evidenceHTML += `<li><span class="badge kg">KG</span> 检索到实体: ${nodes.join(', ')}</li>`;
                        }
                    }
                });
                evidenceHTML += '</ul></div>';
            }

            let debugHTML = `
                <details class="debug-details">
                    <summary>技术细节</summary>
                    <div class="debug-info-container">
            `;

            if (data.consistency_check) {
                const check = data.consistency_check;
                debugHTML += `
                    <div class="debug-info-section">
                        <h4>一致性校验</h4>
                        <pre><code>结果: ${check.result}\n原因: ${check.reason}</code></pre>
                    </div>
                `;
            }
            
            const kgAnswer = data.answers?.kg;
            if (kgAnswer && Object.keys(kgAnswer).length > 0) {
                 debugHTML += `
                    <div class="debug-info-section">
                        <h4>知识图谱 (KG) 原始输出</h4>
                        <pre><code>${JSON.stringify(kgAnswer, null, 2)}</code></pre>
                    </div>
                `;
            }

            const ragAnswer = data.answers?.rag;
            if (ragAnswer && Object.keys(ragAnswer).length > 0) {
                 debugHTML += `
                    <div class="debug-info-section">
                        <h4>RAG 原始输出</h4>
                        <pre><code>${JSON.stringify(ragAnswer, null, 2)}</code></pre>
                    </div>
                `;
            }
            
            debugHTML += `</div></details>`;

            messageHTML = `
                <div class="message-icon">🤖</div>
                <div class="message-content">
                    ${finalAnswer}
                    ${evidenceHTML}
                    ${debugHTML}
                </div>
            `;
        }

        messageDiv.innerHTML = messageHTML;
        chatBox.appendChild(messageDiv);
        chatBox.scrollTop = chatBox.scrollHeight;
    }
});
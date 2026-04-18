// LLM-Real Chat Interface JavaScript

class ChatApp {
    constructor() {
        this.apiBaseUrl = 'http://localhost:8000';
        this.currentSessionId = null;
        this.isGenerating = false;

        this.init();
    }

    init() {
        this.cacheElements();
        this.bindEvents();
        this.checkHealth();
    }

    cacheElements() {
        this.elements = {
            newChatBtn: document.getElementById('newChatBtn'),
            sendBtn: document.getElementById('sendBtn'),
            messageInput: document.getElementById('messageInput'),
            messages: document.getElementById('messages'),
            sessionsList: document.getElementById('sessionsList'),
            chatTitle: document.getElementById('chatTitle'),
            settingsBtn: document.getElementById('settingsBtn'),
            settingsModal: document.getElementById('settingsModal'),
            closeSettings: document.getElementById('closeSettings'),
            clearBtn: document.getElementById('clearBtn'),
            temperature: document.getElementById('temperature'),
            tempValue: document.getElementById('tempValue'),
            topP: document.getElementById('topP'),
            topPValue: document.getElementById('topPValue'),
            maxTokens: document.getElementById('maxTokens'),
            modelStatus: document.getElementById('modelStatus'),
        };
    }

    bindEvents() {
        // New chat
        this.elements.newChatBtn.addEventListener('click', () => this.startNewChat());

        // Send message
        this.elements.sendBtn.addEventListener('click', () => this.sendMessage());
        this.elements.messageInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.sendMessage();
            }
        });

        // Auto-resize textarea
        this.elements.messageInput.addEventListener('input', () => {
            this.autoResize();
            this.toggleSendButton();
        });

        // Settings modal
        this.elements.settingsBtn.addEventListener('click', () => {
            this.elements.settingsModal.classList.add('active');
        });
        this.elements.closeSettings.addEventListener('click', () => {
            this.elements.settingsModal.classList.remove('active');
        });

        // Settings sliders
        this.elements.temperature.addEventListener('input', (e) => {
            this.elements.tempValue.textContent = e.target.value;
        });
        this.elements.topP.addEventListener('input', (e) => {
            this.elements.topPValue.textContent = e.target.value;
        });

        // Clear chat
        this.elements.clearBtn.addEventListener('click', () => this.clearCurrentChat());

        // Suggestion buttons
        document.querySelectorAll('.suggestion-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                this.elements.messageInput.value = e.target.dataset.prompt;
                this.autoResize();
                this.toggleSendButton();
                this.elements.messageInput.focus();
            });
        });
    }

    autoResize() {
        const textarea = this.elements.messageInput;
        textarea.style.height = 'auto';
        textarea.style.height = Math.min(textarea.scrollHeight, 200) + 'px';
    }

    toggleSendButton() {
        const hasContent = this.elements.messageInput.value.trim().length > 0;
        this.elements.sendBtn.disabled = !hasContent || this.isGenerating;
    }

    async checkHealth() {
        try {
            const response = await fetch(`${this.apiBaseUrl}/health`);
            const data = await response.json();

            if (data.model_loaded) {
                this.elements.modelStatus.textContent = 'Online';
                this.loadModelInfo();
            } else {
                this.elements.modelStatus.textContent = 'Offline';
            }
        } catch (error) {
            this.elements.modelStatus.textContent = 'Disconnected';
            console.error('Health check failed:', error);
        }
    }

    async loadModelInfo() {
        try {
            const response = await fetch(`${this.apiBaseUrl}/model/info`);
            const data = await response.json();
            console.log('Model info:', data);
        } catch (error) {
            console.error('Failed to load model info:', error);
        }
    }

    startNewChat() {
        this.currentSessionId = null;
        this.elements.messages.innerHTML = `
            <div class="welcome-message">
                <h2>Welcome to LLM-Real</h2>
                <p>Your locally-built, open-source large language model.</p>
                <div class="suggestions">
                    <button class="suggestion-btn" data-prompt="Explain how transformers work in simple terms">
                        Explain transformers
                    </button>
                    <button class="suggestion-btn" data-prompt="Write a Python function to calculate fibonacci numbers">
                        Write Python code
                    </button>
                    <button class="suggestion-btn" data-prompt="What are the benefits of training your own LLM?">
                        Benefits of custom LLM
                    </button>
                    <button class="suggestion-btn" data-prompt="Help me debug this code: def add(a, b): return a - b">
                        Debug code
                    </button>
                </div>
            </div>
        `;
        this.elements.chatTitle.textContent = 'New Chat';

        // Re-bind suggestion events
        document.querySelectorAll('.suggestion-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                this.elements.messageInput.value = e.target.dataset.prompt;
                this.autoResize();
                this.toggleSendButton();
                this.elements.messageInput.focus();
            });
        });

        this.updateSessionsList();
    }

    async sendMessage() {
        const message = this.elements.messageInput.value.trim();
        if (!message || this.isGenerating) return;

        // Clear welcome message if present
        if (this.elements.messages.querySelector('.welcome-message')) {
            this.elements.messages.innerHTML = '';
        }

        // Add user message
        this.addMessage('user', message);

        // Clear input
        this.elements.messageInput.value = '';
        this.elements.messageInput.style.height = 'auto';
        this.toggleSendButton();

        // Show loading
        this.isGenerating = true;
        this.toggleSendButton();
        const loadingId = this.addLoadingMessage();

        try {
            const response = await fetch(`${this.apiBaseUrl}/chat`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    message: message,
                    session_id: this.currentSessionId,
                    temperature: parseFloat(this.elements.temperature.value),
                    top_p: parseFloat(this.elements.topP.value),
                    max_tokens: parseInt(this.elements.maxTokens.value),
                }),
            });

            const data = await response.json();

            if (response.ok) {
                this.currentSessionId = data.session_id;
                this.removeLoadingMessage(loadingId);
                this.addMessage('assistant', data.response);
                this.updateSessionsList();
            } else {
                throw new Error(data.detail || 'Failed to get response');
            }
        } catch (error) {
            this.removeLoadingMessage(loadingId);
            this.addMessage('assistant', `Error: ${error.message}. Please check if the backend is running.`);
            console.error('Chat error:', error);
        } finally {
            this.isGenerating = false;
            this.toggleSendButton();
        }
    }

    addMessage(role, content) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${role}`;

        const avatar = role === 'user' ? 'U' : 'AI';
        const formattedContent = this.formatMessage(content);

        messageDiv.innerHTML = `
            <div class="message-avatar">${avatar}</div>
            <div class="message-content">${formattedContent}</div>
        `;

        this.elements.messages.appendChild(messageDiv);
        this.scrollToBottom();

        return messageDiv;
    }

    formatMessage(content) {
        // Simple markdown-like formatting
        let formatted = this.escapeHtml(content);

        // Code blocks
        formatted = formatted.replace(/```(\w+)?\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>');

        // Inline code
        formatted = formatted.replace(/`([^`]+)`/g, '<code>$1</code>');

        // Bold
        formatted = formatted.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');

        // Italic
        formatted = formatted.replace(/\*(.+?)\*/g, '<em>$1</em>');

        // Line breaks
        formatted = formatted.replace(/\n/g, '<br>');

        return formatted;
    }

    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    addLoadingMessage() {
        const id = 'loading-' + Date.now();
        const messageDiv = document.createElement('div');
        messageDiv.className = 'message assistant';
        messageDiv.id = id;
        messageDiv.innerHTML = `
            <div class="message-avatar">AI</div>
            <div class="message-content">
                <div class="loading">
                    <span></span>
                    <span></span>
                    <span></span>
                </div>
            </div>
        `;
        this.elements.messages.appendChild(messageDiv);
        this.scrollToBottom();
        return id;
    }

    removeLoadingMessage(id) {
        const element = document.getElementById(id);
        if (element) {
            element.remove();
        }
    }

    scrollToBottom() {
        this.elements.messages.scrollTop = this.elements.messages.scrollHeight;
    }

    updateSessionsList() {
        // This would be populated from the backend in a real implementation
        // For now, just show current session
        if (this.currentSessionId) {
            this.elements.sessionsList.innerHTML = `
                <div class="session-item active">
                    <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>
                    <span>Current Chat</span>
                </div>
            `;
        }
    }

    clearCurrentChat() {
        if (this.currentSessionId) {
            fetch(`${this.apiBaseUrl}/chat/${this.currentSessionId}`, {
                method: 'DELETE',
            }).then(() => {
                this.startNewChat();
            });
        } else {
            this.startNewChat();
        }
    }
}

// Initialize app when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    window.chatApp = new ChatApp();
});

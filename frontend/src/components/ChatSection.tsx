import {
  AlertCircle,
  BookOpen,
  LoaderCircle,
  MessageSquare,
  Send,
  Sparkles,
} from 'lucide-react'
import type { ChatMessage } from '../types'
import type { RefObject, FormEvent } from 'react'

interface ChatProps {
  messages: ChatMessage[]
  input: string
  isChatting: boolean
  error: string
  endRef: RefObject<HTMLDivElement | null>
  onInputChange: (value: string) => void
  onSubmit: (event: FormEvent<HTMLFormElement>) => void
}

export function ChatSection({
  messages,
  input,
  isChatting,
  error,
  endRef,
  onInputChange,
  onSubmit,
}: ChatProps) {
  return (
    <section className="section-page chat-page">
      <div className="section-title-row">
        <div>
          <div className="eyebrow">ASK YOUR KNOWLEDGE BASE</div>
          <h1>AI Chat</h1>
          <p>Get answers grounded in your uploaded documents.</p>
        </div>
        <div className="chat-model-badge">
          <span className="status-dot" />Gemini powered
        </div>
      </div>

      <div className="panel chat-panel">
        {messages.length === 0 ? (
          <div className="chat-empty-content">
            <div className="chat-empty-icon"><Sparkles size={27} /></div>
            <h2>Your knowledge, one question away.</h2>
            <p>Ask for summaries, findings, or document-specific answers.</p>
            <div className="chat-suggestions">
              <button onClick={() => onInputChange('Summarize my documents.')}>
                Summarize my documents
              </button>
              <button onClick={() => onInputChange('What documents have I uploaded?')}>
                List uploaded documents
              </button>
            </div>
          </div>
        ) : (
          <div className="chat-messages">
            {messages.map((message) => (
              <div className={`chat-message ${message.role}`} key={message.id}>
                <div className="chat-message-avatar">
                  {message.role === 'assistant' ? <Sparkles size={17} /> : <MessageSquare size={17} />}
                </div>
                <div className="chat-message-body">
                  <div className="chat-message-author">
                    {message.role === 'assistant' ? 'DocuMind AI' : 'You'}
                  </div>
                  <div className="chat-message-content">{message.content}</div>
                  {message.sources && message.sources.length > 0 && (
                    <div className="source-list">
                      <div className="source-list-heading">
                        <BookOpen size={15} />Sources ({message.sources.length})
                      </div>
                      {message.sources.map((source) => (
                        <details className="source-card" key={source.chunk_id}>
                          <summary>
                            <span className="source-label">{source.source_label}</span>
                            <span className="source-filename">
                              {source.filename}{source.page !== null && ` · Page ${source.page}`}
                            </span>
                            <span className="source-score">
                              {(source.similarity * 100).toFixed(1)}%
                            </span>
                          </summary>
                          <p>{source.content}</p>
                          <span className="source-distance">
                            Cosine distance: {source.distance.toFixed(4)}
                          </span>
                        </details>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}
            {isChatting && (
              <div className="chat-message assistant">
                <div className="chat-message-avatar"><Sparkles size={17} /></div>
                <div className="chat-message-body">
                  <div className="chat-message-author">DocuMind AI</div>
                  <div className="chat-loading">
                    <LoaderCircle size={17} className="spin-icon" />
                    Searching documents and generating an answer...
                  </div>
                </div>
              </div>
            )}
            <div ref={endRef} />
          </div>
        )}

        {error && (
          <div className="integration-feedback error-feedback" role="alert">
            <AlertCircle size={17} /><span>{error}</span>
          </div>
        )}

        <form className="chat-composer" onSubmit={onSubmit}>
          <input
            value={input}
            onChange={(event) => onInputChange(event.target.value)}
            placeholder="Ask a question about your documents..."
            maxLength={4000}
            disabled={isChatting}
          />
          <button
            type="submit"
            className="primary-button"
            disabled={!input.trim() || isChatting}
          >
            {isChatting ? <LoaderCircle size={17} className="spin-icon" /> : <Send size={17} />}
            Send
          </button>
        </form>
        <div className="chat-disclaimer">
          Answers are generated using retrieved document context.
        </div>
      </div>
    </section>
  )
}

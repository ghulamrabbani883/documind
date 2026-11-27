import {
  ArrowRight,
  CheckCircle2,
  FileText,
  Files,
  FolderOpen,
  MessageSquare,
  ShieldCheck,
  Sparkles,
  Upload,
  Plus,
} from 'lucide-react'
import type { ChatMessage, UploadedDocument } from '../types'

interface OverviewProps {
  documents: UploadedDocument[]
  messages: ChatMessage[]
  onOpenPicker: () => void
  onOpenChat: () => void
  onOpenDocuments: () => void
}

export function OverviewSection({
  documents,
  messages,
  onOpenPicker,
  onOpenChat,
  onOpenDocuments,
}: OverviewProps) {
  const questionsAsked = messages.filter((message) => message.role === 'user').length
  const groundedAnswers = messages.filter(
    (message) =>
      message.role === 'assistant' &&
      (message.sources?.length ?? 0) > 0,
  ).length
  const totalChunks = documents.reduce(
    (total, document) => total + document.chunk_count,
    0,
  )

  return (
    <>
      <section className="welcome-section">
        <div>
          <div className="eyebrow"><Sparkles size={14} />YOUR AI KNOWLEDGE ASSISTANT</div>
          <h1>Your knowledge,<br /><span>within reach.</span></h1>
          <p className="welcome-description">
            Bring your documents together and turn them into answers.
          </p>
          <div className="welcome-actions">
            <button className="primary-button" onClick={onOpenPicker}>
              <Upload size={17} /> Upload documents
            </button>
            <button className="secondary-button" onClick={onOpenChat}>
              Open AI chat <ArrowRight size={16} />
            </button>
          </div>
        </div>
      </section>

      <section className="stats-grid">
        <div className="stat-card">
          <div className="stat-icon purple"><Files size={19} /></div>
          <div className="stat-label">Documents</div>
          <div className="stat-value">{documents.length}</div>
        </div>
        <div className="stat-card">
          <div className="stat-icon blue"><FolderOpen size={19} /></div>
          <div className="stat-label">Knowledge chunks</div>
          <div className="stat-value">{totalChunks}</div>
        </div>
        <div className="stat-card">
          <div className="stat-icon green"><MessageSquare size={19} /></div>
          <div className="stat-label">Questions asked</div>
          <div className="stat-value">{questionsAsked}</div>
        </div>
        <div className="stat-card">
          <div className="stat-icon orange"><ShieldCheck size={19} /></div>
          <div className="stat-label">Grounded answers</div>
          <div className="stat-value">{groundedAnswers}</div>
        </div>
      </section>

      <section className="panel recent-panel">
        <div className="recent-heading">
          <div><h2>Recent documents</h2><p>Your uploaded files.</p></div>
          <button className="view-all-button" onClick={onOpenDocuments}>
            View library <ArrowRight size={15} />
          </button>
        </div>
        {documents.length === 0 ? (
          <div className="empty-library">
            <div className="empty-library-icon"><Files size={23} /></div>
            <strong>No documents uploaded</strong>
            <span>Upload a document to populate your workspace.</span>
            <button className="empty-upload-button" onClick={onOpenPicker}>
              <Plus size={16} /> Add your first document
            </button>
          </div>
        ) : (
          <div className="recent-document-list">
            {documents.slice(-5).reverse().map((document) => (
              <div className="recent-document-item" key={document.document_id}>
                <FileText size={19} />
                <div>
                  <strong>{document.filename}</strong>
                  <span>{document.chunk_count} chunks · {document.character_count.toLocaleString()} characters</span>
                </div>
                <CheckCircle2 size={17} className="success-icon" />
              </div>
            ))}
          </div>
        )}
      </section>
    </>
  )
}

import { useMemo, useState } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  FileText,
  FolderOpen,
  LoaderCircle,
  Plus,
  Search,
  Trash2,
  Upload,
} from 'lucide-react'
import type { DocumentUploadResult } from '../lib/api'
import type { UploadedDocument } from '../types'

interface DocumentsProps {
  documents: UploadedDocument[]
  isLoading: boolean
  isResetting: boolean
  error: string
  uploadResults: DocumentUploadResult[]
  onOpenPicker: () => void
  onDelete: (documentId: string) => Promise<void>
  onReset: () => Promise<void>
}

export function DocumentsSection({
  documents,
  isLoading,
  isResetting,
  error,
  uploadResults,
  onOpenPicker,
  onDelete,
  onReset,
}: DocumentsProps) {
  const [search, setSearch] = useState('')
  const filtered = useMemo(
    () =>
      documents.filter((document) =>
        document.filename.toLowerCase().includes(search.toLowerCase()),
      ),
    [documents, search],
  )

  return (
    <section className="section-page">
      <div className="section-title-row">
        <div>
          <div className="eyebrow">KNOWLEDGE MANAGEMENT</div>
          <h1>Documents</h1>
          <p>Manage your persistent knowledge base.</p>
        </div>
        <div>
          <button
            className="primary-button"
            onClick={onOpenPicker}
            type="button"
          >
            <Plus size={17} /> Add documents
          </button>
        </div>
      </div>

      {error && (
        <div className="integration-feedback error-feedback" role="alert">
          <AlertCircle size={17} /><span>{error}</span>
        </div>
      )}

      <div className="panel document-library-panel">
        <div className="library-toolbar">
          <div className="search-box">
            <Search size={17} />
            <input
              placeholder="Search documents..."
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
          </div>
          <span className="document-count">{documents.length} documents</span>
          <button
            className="secondary-button"
            onClick={() => void onReset()}
            disabled={isResetting || documents.length === 0}
            type="button"
          >
            {isResetting ? <LoaderCircle size={16} className="spin-icon" /> : <Trash2 size={16} />}
            Reset knowledge base
          </button>
        </div>

        {isLoading ? (
          <div className="empty-library large">
            <LoaderCircle size={25} className="spin-icon" />
            <strong>Loading documents...</strong>
          </div>
        ) : filtered.length === 0 ? (
          <div className="empty-library large">
            <div className="empty-library-icon"><FolderOpen size={25} /></div>
            <strong>{search ? 'No matching documents' : 'No documents uploaded'}</strong>
            <span>{search ? 'Try a different search term.' : 'Upload PDF, DOCX or TXT files.'}</span>
            {!search && (
              <button className="primary-button" onClick={onOpenPicker}>
                <Upload size={16} /> Upload documents
              </button>
            )}
          </div>
        ) : (
          <div className="document-list">
            {filtered.map((document) => (
              <div className="document-list-item" key={document.document_id}>
                <div className="document-list-icon"><FileText size={21} /></div>
                <div className="document-list-info">
                  <strong>{document.filename}</strong>
                  <span>
                    {document.pages_extracted !== null
                      ? `${document.pages_extracted} pages · `
                      : ''}
                    {document.chunk_count} chunks · {document.character_count.toLocaleString()} characters
                  </span>
                </div>
                <span className="document-status"><CheckCircle2 size={15} />Indexed</span>
                <button
                  className="secondary-button"
                  aria-label={`Delete ${document.filename}`}
                  onClick={() => void onDelete(document.document_id)}
                  type="button"
                >
                  <Trash2 size={16} />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      {uploadResults.map((result, index) => (
        <div
          className={`upload-result ${result.status === 'success' ? 'upload-success' : 'upload-failure'}`}
          key={`${result.filename}-${index}`}
        >
          {result.status === 'success' ? <CheckCircle2 size={17} /> : <AlertCircle size={17} />}
          <div>
            <strong>{result.filename}</strong>
            <span>{result.status === 'success' ? `${result.character_count.toLocaleString()} characters extracted` : result.error}</span>
          </div>
        </div>
      ))}
    </section>
  )
}

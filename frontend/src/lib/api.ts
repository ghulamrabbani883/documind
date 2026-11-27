
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1'

// ─── Types ───────────────────────────────────────────────

export interface DocumentUploadResult {
  filename: string
  document_id: string | null
  status: 'success' | 'error'
  pages_extracted: number | null
  character_count: number
  preview: string | null
  error: string | null
}

export interface DocumentUploadResponse {
  total_files: number
  successful_files: number
  failed_files: number
  results: DocumentUploadResult[]
}

export interface DocumentMetadata {
  document_id: string
  filename: string
  file_type: string
  chunk_count: number
  pages_extracted: number | null
  character_count: number
  uploaded_at: string | null
}

export interface DocumentListResponse {
  total_documents: number
  documents: DocumentMetadata[]
}

export interface DocumentDeleteResponse {
  document_id: string
  deleted_chunks: number
}

export interface KnowledgeBaseResetResponse {
  deleted_chunks: number
  deleted_files: number
}

export interface ChatSource {
  source_label: string
  document_id: string
  filename: string
  page: number | null
  chunk_id: string
  content: string
  similarity: number
  distance: number
}

export interface ChatRequest {
  question: string
  document_id?: string | null
  top_k?: number
  min_similarity?: number
}

export interface ChatResponse {
  question: string
  answer: string
  sources: ChatSource[]
  retrieved_chunks: number
}

// ─── API Error ───────────────────────────────────────────

export class ApiError extends Error {
  status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

// ─── Response Handler ────────────────────────────────────

async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let message = `Request failed (${response.status})`

    try {
      const body = await response.json()

      if (typeof body.detail === 'string') {
        message = body.detail
      } else if (Array.isArray(body.detail)) {
        message = body.detail
          .map((item: { msg?: string }) => item.msg || 'Invalid request')
          .join(', ')
      }
    } catch {
      // Keep the default error message.
    }

    throw new ApiError(message, response.status)
  }

  return response.json() as Promise<T>
}

// ─── Document API ────────────────────────────────────────

export async function uploadDocuments(
  files: File[],
): Promise<DocumentUploadResponse> {
  const formData = new FormData()

  files.forEach((file) => {
    formData.append('files', file)
  })

  const response = await fetch(`${API_BASE_URL}/documents/upload`, {
    method: 'POST',
    body: formData,
  })

  return handleResponse<DocumentUploadResponse>(response)
}

export async function listDocuments(): Promise<DocumentListResponse> {
  const response = await fetch(`${API_BASE_URL}/documents`)
  return handleResponse<DocumentListResponse>(response)
}

export async function deleteDocument(
  documentId: string,
): Promise<DocumentDeleteResponse> {
  const response = await fetch(
    `${API_BASE_URL}/documents/${encodeURIComponent(documentId)}`,
    { method: 'DELETE' },
  )
  return handleResponse<DocumentDeleteResponse>(response)
}

export async function resetKnowledgeBase(): Promise<KnowledgeBaseResetResponse> {
  const response = await fetch(`${API_BASE_URL}/documents`, {
    method: 'DELETE',
  })
  return handleResponse<KnowledgeBaseResetResponse>(response)
}

// ─── Chat API ───────────────────────────────────────────

export async function sendChatMessage(
  request: ChatRequest,
): Promise<ChatResponse> {
  const response = await fetch(`${API_BASE_URL}/chat`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(request),
  })

  return handleResponse<ChatResponse>(response)
}

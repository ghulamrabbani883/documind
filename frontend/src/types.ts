import type { ChatSource } from './lib/api'

export type Section = 'Overview' | 'Documents' | 'Chat'

export interface UploadedDocument {
  document_id: string
  filename: string
  file_type: string
  pages_extracted: number | null
  character_count: number
  chunk_count: number
  uploaded_at: string | null
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  sources?: ChatSource[]
}

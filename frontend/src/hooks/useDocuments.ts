import { useCallback, useEffect, useState } from 'react'
import {
  deleteDocument,
  listDocuments,
  resetKnowledgeBase,
  uploadDocuments,
  type DocumentUploadResponse,
  type DocumentUploadResult,
} from '../lib/api'
import type { UploadedDocument } from '../types'

export function useDocuments() {
  const [documents, setDocuments] = useState<UploadedDocument[]>([])
  const [uploadResults, setUploadResults] = useState<DocumentUploadResult[]>([])
  const [isLoading, setIsLoading] = useState(true)
  const [isUploading, setIsUploading] = useState(false)
  const [isResetting, setIsResetting] = useState(false)
  const [error, setError] = useState('')

  const refresh = useCallback(async () => {
    setIsLoading(true)
    setError('')
    try {
      const response = await listDocuments()
      setDocuments(
        response.documents.map((document) => ({
          document_id: document.document_id,
          filename: document.filename,
          file_type: document.file_type,
          pages_extracted: document.pages_extracted,
          character_count: document.character_count,
          chunk_count: document.chunk_count,
          uploaded_at: document.uploaded_at,
        })),
      )
    } catch (loadError) {
      setError(
        loadError instanceof Error
          ? loadError.message
          : 'Unable to load documents.',
      )
    } finally {
      setIsLoading(false)
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const upload = async (files: File[]): Promise<DocumentUploadResponse> => {
    setIsUploading(true)
    setError('')
    setUploadResults([])
    try {
      const response = await uploadDocuments(files)
      setUploadResults(response.results)
      await refresh()
      if (response.failed_files > 0) {
        setError(
          `${response.successful_files} file(s) uploaded successfully. ${response.failed_files} file(s) failed.`,
        )
      }
      return response
    } catch (uploadError) {
      setError(
        uploadError instanceof Error
          ? uploadError.message
          : 'Unable to upload documents.',
      )
      throw uploadError
    } finally {
      setIsUploading(false)
    }
  }

  const remove = async (documentId: string) => {
    await deleteDocument(documentId)
    await refresh()
  }

  const reset = async () => {
    setIsResetting(true)
    setError('')
    try {
      await resetKnowledgeBase()
      await refresh()
    } finally {
      setIsResetting(false)
    }
  }

  return {
    documents,
    uploadResults,
    isLoading,
    isUploading,
    isResetting,
    error,
    refresh,
    upload,
    remove,
    reset,
  }
}

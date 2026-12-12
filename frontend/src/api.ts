export type Readiness = {
  ready: boolean
  reason: string | null
}

export type QueryResponse = {
  answer: string
  outcome: 'answered' | 'refused'
  run_id: string
}

export type DocumentSummary = {
  name: string
  size_bytes: number
}

export type DocumentsResponse = {
  documents: DocumentSummary[]
}

export type IngestionResponse = {
  uploaded_files: string[]
  raw_documents: number
  chunks: number
  skipped_documents: number
  collection: string
  ready: boolean
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init)
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = body?.detail
    const message = typeof detail === 'string'
      ? detail
      : detail?.reason || detail?.message || `Request failed (${response.status})`
    throw new Error(message)
  }
  return body as T
}

export function getReadiness(): Promise<Readiness> {
  return request('/ready')
}

export function queryRag(question: string): Promise<QueryResponse> {
  return request('/query', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  })
}

export function getDocuments(): Promise<DocumentsResponse> {
  return request('/documents')
}

export function uploadDocuments(files: File[]): Promise<IngestionResponse> {
  const body = new FormData()
  files.forEach((file) => body.append('files', file))
  return request('/documents', { method: 'POST', body })
}

export function replaceDocument(name: string, file: File): Promise<IngestionResponse> {
  const body = new FormData()
  body.append('file', file)
  return request(`/documents/${encodeURIComponent(name)}`, { method: 'PUT', body })
}

export function deleteDocument(name: string): Promise<IngestionResponse> {
  return request(`/documents/${encodeURIComponent(name)}`, { method: 'DELETE' })
}

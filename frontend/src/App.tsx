import { FormEvent, useEffect, useRef, useState } from 'react'
import {
  deleteDocument,
  DocumentSummary,
  getDocuments,
  getReadiness,
  queryRag,
  replaceDocument,
  uploadDocuments,
} from './api'

type Message = {
  id: string
  role: 'user' | 'assistant'
  text: string
  outcome?: 'answered' | 'refused'
  runId?: string
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [question, setQuestion] = useState('')
  const [ready, setReady] = useState(false)
  const [readinessReason, setReadinessReason] = useState('Checking knowledge base…')
  const [documents, setDocuments] = useState<DocumentSummary[]>([])
  const [selectedFiles, setSelectedFiles] = useState<File[]>([])
  const [asking, setAsking] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [notice, setNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null)
  const [replacementTarget, setReplacementTarget] = useState<string | null>(null)
  const endRef = useRef<HTMLDivElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const replacementInputRef = useRef<HTMLInputElement>(null)

  async function refreshDocuments() {
    const result = await getDocuments()
    setDocuments(result.documents)
  }

  useEffect(() => {
    let active = true
    Promise.allSettled([getReadiness(), getDocuments()]).then((results) => {
      if (!active) return
      const readiness = results[0]
      if (readiness.status === 'fulfilled') {
        setReady(readiness.value.ready)
        setReadinessReason(readiness.value.ready ? 'Knowledge base ready' : readiness.value.reason || 'Index not available')
      } else {
        setReady(false)
        setReadinessReason(readiness.reason.message || 'API unavailable')
      }
      if (results[1].status === 'fulfilled') setDocuments(results[1].value.documents)
    })
    return () => { active = false }
  }, [])

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, asking])

  async function submitQuestion(event: FormEvent) {
    event.preventDefault()
    const trimmed = question.trim()
    if (!trimmed || asking || uploading || !ready) return

    const userId = crypto.randomUUID()
    setMessages((current) => [...current, { id: userId, role: 'user', text: trimmed }])
    setQuestion('')
    setAsking(true)
    setNotice(null)
    try {
      const response = await queryRag(trimmed)
      setMessages((current) => [...current, {
        id: crypto.randomUUID(),
        role: 'assistant',
        text: response.answer,
        outcome: response.outcome,
        runId: response.run_id,
      }])
    } catch (error) {
      setMessages((current) => [...current, {
        id: crypto.randomUUID(),
        role: 'assistant',
        text: error instanceof Error ? error.message : 'Unable to answer right now.',
        outcome: 'refused',
      }])
    } finally {
      setAsking(false)
    }
  }

  async function submitFiles(event: FormEvent) {
    event.preventDefault()
    if (!selectedFiles.length || uploading || asking) return
    setUploading(true)
    setNotice(null)
    try {
      const result = await uploadDocuments(selectedFiles)
      setSelectedFiles([])
      if (fileInputRef.current) fileInputRef.current.value = ''
      await refreshDocuments()
      setReady(result.ready)
      setReadinessReason(result.ready ? 'Knowledge base ready' : 'Ingestion completed, but the index is not ready')
      setNotice({
        kind: 'success',
        text: `Indexed ${result.chunks} chunks from ${result.raw_documents} document pages/files.`,
      })
    } catch (error) {
      setNotice({ kind: 'error', text: error instanceof Error ? error.message : 'Upload failed.' })
    } finally {
      setUploading(false)
    }
  }

  function chooseReplacement(name: string) {
    setReplacementTarget(name)
    if (replacementInputRef.current) {
      replacementInputRef.current.value = ''
      replacementInputRef.current.click()
    }
  }

  async function replaceSelectedDocument(file: File | undefined) {
    if (!file || !replacementTarget || uploading || asking) return
    const target = replacementTarget
    setUploading(true)
    setNotice(null)
    try {
      const result = await replaceDocument(target, file)
      await refreshDocuments()
      setReady(result.ready)
      setReadinessReason(result.ready ? 'Knowledge base ready' : 'Replacement complete, but the index is not ready')
      setNotice({ kind: 'success', text: `Replaced ${target} and rebuilt ${result.chunks} indexed chunks.` })
    } catch (error) {
      setNotice({ kind: 'error', text: error instanceof Error ? error.message : 'Replacement failed.' })
    } finally {
      setReplacementTarget(null)
      setUploading(false)
    }
  }

  async function removeDocument(name: string) {
    if (uploading || asking || !window.confirm(`Delete ${name} and rebuild the knowledge base?`)) return
    setUploading(true)
    setNotice(null)
    try {
      const result = await deleteDocument(name)
      await refreshDocuments()
      setReady(result.ready)
      setReadinessReason(result.ready ? 'Knowledge base ready' : 'The knowledge base is empty; upload a document first.')
      setNotice({ kind: 'success', text: `Deleted ${name} and rebuilt the knowledge base.` })
    } catch (error) {
      setNotice({ kind: 'error', text: error instanceof Error ? error.message : 'Deletion failed.' })
    } finally {
      setUploading(false)
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">R</div>
          <div>
            <h1>RAG Custom</h1>
            <p>Grounded answers, local context</p>
          </div>
        </div>

        <section className="sidebar-section">
          <div className="section-heading">
            <h2>Knowledge base</h2>
            <span className={`status-dot ${ready ? 'ready' : ''}`} title={readinessReason} />
          </div>
          <p className="status-copy">{readinessReason}</p>

          <div className="document-list">
            {documents.length === 0 ? (
              <div className="empty-docs">No documents yet.</div>
            ) : documents.map((document) => (
              <div className="document-row" key={document.name}>
                <span className="file-glyph">DOC</span>
                <div>
                  <strong title={document.name}>{document.name}</strong>
                  <small>{formatBytes(document.size_bytes)}</small>
                </div>
                <div className="document-actions">
                  <button type="button" onClick={() => chooseReplacement(document.name)} disabled={uploading || asking} aria-label={`Replace ${document.name}`}>Replace</button>
                  <button type="button" className="delete-action" onClick={() => removeDocument(document.name)} disabled={uploading || asking} aria-label={`Delete ${document.name}`}>Delete</button>
                </div>
              </div>
            ))}
          </div>
        </section>

        <input
          ref={replacementInputRef}
          className="file-input"
          type="file"
          hidden
          accept=".pdf,.md,.markdown,.txt"
          disabled={uploading || asking}
          onChange={(event) => replaceSelectedDocument(event.target.files?.[0])}
        />

        <form className="upload-card" onSubmit={submitFiles}>
          <label className="upload-label" htmlFor="documents">
            <span className="upload-icon">＋</span>
            <strong>Add documents</strong>
            <small>PDF, Markdown, or text</small>
          </label>
          <input
            ref={fileInputRef}
            id="documents"
            className="file-input"
            type="file"
            accept=".pdf,.md,.markdown,.txt"
            multiple
            disabled={uploading || asking}
            onChange={(event) => setSelectedFiles(Array.from(event.target.files || []))}
          />
          {selectedFiles.length > 0 && (
            <div className="selected-files">
              {selectedFiles.map((file) => <span key={`${file.name}-${file.size}`}>{file.name}</span>)}
            </div>
          )}
          <button className="secondary-button" type="submit" disabled={!selectedFiles.length || uploading || asking}>
            {uploading ? 'Rebuilding index…' : 'Upload & index'}
          </button>
          <p className="upload-warning">Uploading rebuilds the complete index and temporarily pauses chat.</p>
        </form>

        <div className="sidebar-footer">Private documents · Citation-enforced answers</div>
      </aside>

      <main className="chat-panel">
        <header className="chat-header">
          <div>
            <p className="eyebrow">Assistant workspace</p>
            <h2>Ask your knowledge base</h2>
          </div>
          <span className={`badge ${ready ? 'online' : ''}`}>{ready ? 'Ready' : 'Needs index'}</span>
        </header>

        {notice && <div className={`notice ${notice.kind}`}>{notice.text}</div>}

        <div className="conversation">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-orbit">✦</div>
              <p className="eyebrow">Evidence before fluency</p>
              <h2>What would you like to know?</h2>
              <p>Ask a question and get an answer grounded in your uploaded sources, complete with citations.</p>
              <div className="suggestions">
                <button onClick={() => setQuestion('Summarize the key ideas in the knowledge base.')}>Summarize key ideas</button>
                <button onClick={() => setQuestion('What sources are currently available?')}>Explore the sources</button>
              </div>
            </div>
          ) : (
            <div className="messages" aria-live="polite">
              {messages.map((message) => (
                <article className={`message ${message.role} ${message.outcome || ''}`} key={message.id}>
                  <div className="avatar">{message.role === 'user' ? 'You' : 'R'}</div>
                  <div className="message-content">
                    <div className="message-label">{message.role === 'user' ? 'You' : 'RAG assistant'}</div>
                    <div className="message-text">{message.text}</div>
                    {message.runId && <div className="run-id">run {message.runId.slice(0, 8)}</div>}
                  </div>
                </article>
              ))}
              {asking && (
                <article className="message assistant">
                  <div className="avatar">R</div>
                  <div className="typing"><i /><i /><i /></div>
                </article>
              )}
              <div ref={endRef} />
            </div>
          )}
        </div>

        <form className="composer-wrap" onSubmit={submitQuestion}>
          <div className="composer">
            <textarea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  event.currentTarget.form?.requestSubmit()
                }
              }}
              placeholder={ready ? 'Ask a question about your documents…' : 'Upload documents to prepare the knowledge base…'}
              rows={1}
              maxLength={2000}
              disabled={asking || uploading || !ready}
            />
            <button className="send-button" type="submit" aria-label="Send question" disabled={!question.trim() || asking || uploading || !ready}>
              ↑
            </button>
          </div>
          <p>Answers are checked against retrieved evidence. Press Enter to send, Shift+Enter for a new line.</p>
        </form>
      </main>
    </div>
  )
}

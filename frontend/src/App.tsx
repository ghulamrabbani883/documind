import { useRef, useState } from 'react'
import { Sidebar } from './components/Sidebar'
import { Topbar } from './components/Topbar'
import { OverviewSection } from './components/OverviewSection'
import { DocumentsSection } from './components/DocumentsSection'
import { ChatSection } from './components/ChatSection'
import { useDocuments } from './hooks/useDocuments'
import { useChat } from './hooks/useChat'
import type { Section } from './types'
import './App.css'

function App() {
  const [activeSection, setActiveSection] = useState<Section>('Overview')
  const fileInputRef = useRef<HTMLInputElement>(null)
  const documents = useDocuments()
  const chat = useChat()

  const openFilePicker = () => fileInputRef.current?.click()

  const handleFiles = async (files: FileList | null) => {
    if (!files) return

    const validFiles = Array.from(files).filter(
      (file) =>
        /\.(pdf|docx|txt)$/i.test(file.name) &&
        file.size > 0 &&
        file.size <= 20 * 1024 * 1024,
    )

    if (validFiles.length > 0) {
      await documents.upload(validFiles)
    }
  }

  return (
    <div className="app-shell">
      <Sidebar
        activeSection={activeSection}
        documents={documents.documents}
        onSectionChange={setActiveSection}
      />

      <main className="main-area">
        <Topbar activeSection={activeSection} />

        <div className="page-content">
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt"
            multiple
            hidden
            onChange={(event) => {
              void handleFiles(event.target.files)
              event.target.value = ''
            }}
          />

          {activeSection === 'Overview' && (
            <OverviewSection
              documents={documents.documents}
              messages={chat.messages}
              onOpenPicker={openFilePicker}
              onOpenChat={() => setActiveSection('Chat')}
              onOpenDocuments={() => setActiveSection('Documents')}
            />
          )}

          {activeSection === 'Documents' && (
            <DocumentsSection
              documents={documents.documents}
              isLoading={documents.isLoading}
              isResetting={documents.isResetting}
              error={documents.error}
              uploadResults={documents.uploadResults}
              onOpenPicker={openFilePicker}
              onDelete={documents.remove}
              onReset={documents.reset}
            />
          )}

          {activeSection === 'Chat' && (
            <ChatSection
              messages={chat.messages}
              input={chat.input}
              isChatting={chat.isChatting}
              error={chat.error}
              endRef={chat.endRef}
              onInputChange={chat.setInput}
              onSubmit={chat.submit}
            />
          )}
        </div>
      </main>
    </div>
  )
}

export default App

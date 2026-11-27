import {
  BookOpen,
  Files,
  LayoutDashboard,
  MessageSquare,
} from 'lucide-react'
import type { Section, UploadedDocument } from '../types'

interface SidebarProps {
  activeSection: Section
  documents: UploadedDocument[]
  onSectionChange: (section: Section) => void
}

export function Sidebar({
  activeSection,
  documents,
  onSectionChange,
}: SidebarProps) {
  const items = [
    { label: 'Overview' as const, icon: LayoutDashboard },
    { label: 'Documents' as const, icon: Files },
    { label: 'Chat' as const, icon: MessageSquare },
  ]

  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark"><BookOpen size={21} /></div>
        <span className="brand-name">documind</span>
      </div>

      <nav className="sidebar-nav">
        {items.map(({ label, icon: Icon }) => (
          <button
            key={label}
            className={`nav-item ${activeSection === label ? 'active' : ''}`}
            onClick={() => onSectionChange(label)}
          >
            <Icon size={18} />
            <span>{label}</span>
            {label === 'Documents' && (
              <span className="nav-count">{documents.length}</span>
            )}
          </button>
        ))}
      </nav>
    </aside>
  )
}

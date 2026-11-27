import { CircleHelp } from 'lucide-react'
import type { Section } from '../types'

export function Topbar({ activeSection }: { activeSection: Section }) {
  return (
    <header className="topbar">
      <div className="breadcrumb">
        <span>Workspace</span>
        <span className="breadcrumb-separator">/</span>
        <strong>{activeSection}</strong>
      </div>
      <div className="topbar-actions">
        <div className="system-status">
          <span className="status-dot" />
          API connected
        </div>
        <button className="help-button" aria-label="Help">
          <CircleHelp size={19} />
        </button>
      </div>
    </header>
  )
}

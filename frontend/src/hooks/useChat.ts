import { useRef, useState, type FormEvent } from 'react'
import { sendChatMessage } from '../lib/api'
import type { ChatMessage } from '../types'

export function useChat() {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [isChatting, setIsChatting] = useState(false)
  const [error, setError] = useState('')
  const endRef = useRef<HTMLDivElement>(null)

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const question = input.trim()
    if (!question || isChatting) return

    setMessages((current) => [
      ...current,
      { id: crypto.randomUUID(), role: 'user', content: question },
    ])
    setInput('')
    setError('')
    setIsChatting(true)

    try {
      const response = await sendChatMessage({ question })
      setMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: 'assistant',
          content: response.answer,
          sources: response.sources,
        },
      ])
    } catch (chatError) {
      setError(
        chatError instanceof Error
          ? chatError.message
          : 'Unable to generate an answer.',
      )
    } finally {
      setIsChatting(false)
      requestAnimationFrame(() => {
        endRef.current?.scrollIntoView({ behavior: 'smooth' })
      })
    }
  }

  return {
    messages,
    input,
    setInput,
    isChatting,
    error,
    endRef,
    submit,
  }
}

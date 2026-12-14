/** 增量解析 SSE；调用方使用流式 TextDecoder。支持 CR/LF/CRLF。 */
export type SSEMessage = { event: string; data: string }

export class SSEParser {
  private line = ''
  private skipLF = false
  private event = 'message'
  private data: string[] = []
  private size = 0
  constructor(private receive: (message: SSEMessage) => void) {}

  push(text: string) {
    for (const char of text) {
      if (this.skipLF) {
        this.skipLF = false
        if (char === '\n') continue
      }
      if (char === '\r' || char === '\n') {
        this.consumeLine()
        this.skipLF = char === '\r'
      } else {
        this.line += char
        if (this.line.length + this.size > 1048576) throw new Error('流式消息过长')
      }
    }
  }

  private consumeLine() {
    const line = this.line
    this.line = ''
    if (!line) {
      const message = { event: this.event, data: this.data.join('\n') }
      const hasData = this.data.length > 0
      this.data = []
      this.event = 'message'
      this.size = 0
      if (hasData) this.receive(message)
      return
    }
    if (line.startsWith(':')) return
    const colon = line.indexOf(':')
    const field = colon === -1 ? line : line.slice(0, colon)
    let value = colon === -1 ? '' : line.slice(colon + 1)
    if (value.startsWith(' ')) value = value.slice(1)
    if (field === 'event') this.event = value
    if (field === 'data') {
      this.data.push(value)
      this.size += value.length + 1
      if (this.size > 1048576) throw new Error('流式消息过长')
    }
  }
}

/** EOF 不等于成功；禁止自动重新提交付费规划请求。 */
export async function consumeSSE(
  body: ReadableStream<Uint8Array>, receive: (message: SSEMessage) => boolean,
  signal?: AbortSignal,
) {
  const reader = body.getReader()
  const decoder = new TextDecoder('utf-8', { fatal: true })
  let terminal = false
  const parser = new SSEParser(message => {
    if (!terminal) terminal = receive(message)
  })
  const cancel = () => { void reader.cancel().catch(() => undefined) }
  signal?.addEventListener('abort', cancel, { once: true })
  try {
    if (signal?.aborted) throw new DOMException('已取消', 'AbortError')
    while (!terminal) {
      const { value, done } = await reader.read()
      if (signal?.aborted) throw new DOMException('已取消', 'AbortError')
      if (done) {
        parser.push(decoder.decode())
        if (!terminal) throw new Error('连接提前结束，未收到最终行程；请手动重试')
        break
      }
      parser.push(decoder.decode(value, { stream: true }))
    }
  } finally {
    signal?.removeEventListener('abort', cancel)
    try { await reader.cancel() } catch { /* 连接可能已关闭 */ }
    reader.releaseLock()
  }
}

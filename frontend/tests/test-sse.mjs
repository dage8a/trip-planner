// node --test tests/test-sse.mjs；使用已安装 TypeScript，无需额外测试依赖。
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import ts from 'typescript'

function compile(path) {
  return ts.transpileModule(readFileSync(new URL(path, import.meta.url), 'utf8'), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 },
  }).outputText
}
const asURL = code => `data:text/javascript;base64,${Buffer.from(code).toString('base64')}`
const sseURL = asURL(compile('../src/services/sse.ts'))
const { SSEParser, consumeSSE } = await import(sseURL)
const apiCode = compile('../src/services/api.ts')
  .replace("from 'axios'", `from '${import.meta.resolve('axios')}'`)
  .replace("from './sse'", `from '${sseURL}'`)
  .replace('import.meta.env.VITE_API_BASE_URL', 'undefined')
const { generateTripPlanStream } = await import(asURL(apiCode))
const frame = (event, data) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`
const validFinal = { response: { success: true, data: { city: '北京', validation: { passed: true } } } }
const responseFor = (text, bytewise = false) => new Response(new ReadableStream({
  start(controller) {
    const bytes = new TextEncoder().encode(text)
    if (bytewise) for (const byte of bytes) controller.enqueue(Uint8Array.of(byte))
    else controller.enqueue(bytes)
    controller.close()
  },
}), { headers: { 'Content-Type': 'text/event-stream' } })

test('SSE parser handles CRLF split across chunks, comments and multiline data', () => {
  const received = []
  const parser = new SSEParser(x => received.push(x))
  for (const char of ': heartbeat\r\nevent: stage\r\ndata: 北京\r\ndata: 天气\r\n\r\n') parser.push(char)
  assert.deepEqual(received, [{ event: 'stage', data: '北京\n天气' }])
})

test('UTF-8 byte boundaries preserve Chinese and stop at final', async () => {
  const events = []
  const response = responseFor(frame('stage', { message: '北京晴☀️' }) + frame('final', validFinal), true)
  await consumeSSE(response.body, message => { events.push(message); return message.event === 'final' })
  assert.equal(JSON.parse(events[0].data).message, '北京晴☀️')
  assert.equal(events.length, 2)
})

test('EOF and incomplete frame cannot be mistaken for success', async () => {
  await assert.rejects(consumeSSE(responseFor(frame('stage', {})).body, () => false), /连接提前结束/)
  await assert.rejects(consumeSSE(responseFor('event: final\ndata: {}').body, () => true), /连接提前结束/)
})

test('Abort cancels a pending stream read', async () => {
  let cancelled = false
  const body = new ReadableStream({ cancel() { cancelled = true } })
  const controller = new AbortController()
  const pending = consumeSSE(body, () => false, controller.signal)
  controller.abort()
  await assert.rejects(pending, { name: 'AbortError' })
  assert.equal(cancelled, true)
})

test('Oversized frame rejected to bound memory', () => {
  const parser = new SSEParser(() => {})
  assert.throws(() => parser.push('data: ' + 'x'.repeat(1048577)), /过长/)
})

test('POST API receives real events and accepts only validated final', async () => {
  const original = globalThis.fetch
  const received = []
  let calls = 0
  try {
    globalThis.fetch = async (url, options) => {
      calls++
      assert.equal(options.method, 'POST')
      assert.match(url, /\/api\/trip\/plan\/stream$/)
      assert.deepEqual(JSON.parse(options.body), { city: '北京' })
      return responseFor(frame('stage', { message: '正在查询' }) + frame('final', validFinal))
    }
    const result = await generateTripPlanStream({ city: '北京' }, e => received.push(e), new AbortController().signal)
    assert.equal(result.data.city, '北京')
    assert.equal(received[0].data.message, '正在查询')
    assert.equal(calls, 1)
    globalThis.fetch = async () => responseFor(frame('final', { response: { success: true, data: {} } }))
    await assert.rejects(generateTripPlanStream({}, () => {}, new AbortController().signal), /验证通过/)
  } finally { globalThis.fetch = original }
})

test('API error, 429 and early EOF do not automatically resubmit', async () => {
  const original = globalThis.fetch
  try {
    for (const [reply, expected] of [
      [responseFor(frame('error', { message: '规划失败', request_id: 'abc' })), /规划失败.*abc/],
      [new Response('{}', { status: 429 }), /执行中/],
      [responseFor(frame('stage', {})), /连接提前结束/],
    ]) {
      let calls = 0
      globalThis.fetch = async () => { calls++; return reply }
      await assert.rejects(generateTripPlanStream({}, () => {}, new AbortController().signal), expected)
      assert.equal(calls, 1)
    }
  } finally { globalThis.fetch = original }
})

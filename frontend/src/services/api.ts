import axios from 'axios'
import type { TripFormData, TripPlanResponse } from '@/types'
import { consumeSSE } from './sse'

export type TripStreamEvent = {
  event: string
  data: { request_id?: string; message?: string; stage?: string; text?: string; attempt?: number }
}

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 600000, // 2分钟超时
  headers: {
    'Content-Type': 'application/json'
  }
})

// 请求拦截器
apiClient.interceptors.request.use(
  (config) => {
    console.log('发送请求:', config.method?.toUpperCase(), config.url)
    return config
  },
  (error) => {
    console.error('请求错误:', error)
    return Promise.reject(error)
  }
)

// 响应拦截器
apiClient.interceptors.response.use(
  (response) => {
    console.log('收到响应:', response.status, response.config.url)
    return response
  },
  (error) => {
    console.error('响应错误:', error.response?.status, error.message)
    return Promise.reject(error)
  }
)

/**
 * 生成旅行计划
 */
export async function generateTripPlan(formData: TripFormData): Promise<TripPlanResponse> {
  try {
    const response = await apiClient.post<TripPlanResponse>('/api/trip/plan', formData)
    return response.data
  } catch (error: any) {
    console.error('生成旅行计划失败:', error)
    throw new Error(error.response?.data?.detail || error.message || '生成旅行计划失败')
  }
}

/** POST + fetch 支持 JSON 请求体和取消；不使用只能 GET 的原生 EventSource。 */
export async function generateTripPlanStream(
  formData: TripFormData, onEvent: (event: TripStreamEvent) => void, signal: AbortSignal,
): Promise<TripPlanResponse> {
  const controller = new AbortController()
  const abort = () => controller.abort()
  signal.addEventListener('abort', abort, { once: true })
  if (signal.aborted) controller.abort()
  // 服务端上限为 10 分钟，客户端多留一分钟接收超时终态。
  const timer = setTimeout(abort, 660000)
  let result: TripPlanResponse | undefined
  try {
    const response = await fetch(`${API_BASE_URL.replace(/\/$/, '')}/api/trip/plan/stream`, {
      method: 'POST', signal: controller.signal,
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify(formData),
    })
    if (!response.ok) {
      if (response.status === 429) throw new Error('当前有规划任务执行中，请稍后重试')
      if (response.status === 422) throw new Error('旅行参数校验失败，请检查日期和必填项')
      throw new Error(`规划接口请求失败（${response.status}）`)
    }
    if (!response.body || !response.headers.get('Content-Type')?.includes('text/event-stream')) {
      throw new Error('接口未返回事件流，请确认后端已更新')
    }
    await consumeSSE(response.body, frame => {
      if (!['accepted', 'stage', 'draft', 'final', 'error'].includes(frame.event)) return false
      const data = JSON.parse(frame.data)
      if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error('流式响应格式错误')
      if (frame.event === 'error') {
        throw new Error(`${typeof data.message === 'string' ? data.message : '规划失败'}（请求编号：${data.request_id || '未知'}）`)
      }
      if (frame.event === 'final') {
        const value = data.response
        if (value?.success !== true || !value?.data || value.data.validation?.passed !== true) {
          throw new Error('未收到验证通过的最终行程')
        }
        result = value as TripPlanResponse
        return true
      }
      onEvent({ event: frame.event, data })
      return false
    }, controller.signal)
    if (!result) throw new Error('未收到最终行程')
    return result
  } catch (error) {
    if (controller.signal.aborted && !signal.aborted) throw new Error('等待超时，请手动重试')
    throw error
  } finally {
    clearTimeout(timer)
    signal.removeEventListener('abort', abort)
  }
}

/**
 * 健康检查
 */
export async function healthCheck(): Promise<any> {
  try {
    const response = await apiClient.get('/health')
    return response.data
  } catch (error: any) {
    console.error('健康检查失败:', error)
    throw new Error(error.message || '健康检查失败')
  }
}

export default apiClient


/** 未知温度与真实零度分别展示；也兼容旧缓存里缺失的字段。 */
export function formatTemperature(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${value}°C`
    : '暂无预报'
}

"""
마케팅 성과 분석 AI 에이전트 — SQL → LLM 파이프라인
=====================================================
PostgreSQL에서 성과 데이터를 뽑아 Claude API로 이상탐지·대응제안 리포트를 생성한다.

구조: SQL 쿼리 → pandas DataFrame → 텍스트 변환 → Claude API → 리포트
"""

import anthropic
import psycopg2
import pandas as pd

# ===== 초기 설정 =====
client = anthropic.Anthropic(api_key="YOUR_API_KEY")

conn = psycopg2.connect(
    host="127.0.0.1",
    dbname="mkt_practice",
    user="postgres",
    password="YOUR_PASSWORD",
    port=5432
)


# =====================================================================
# 1. 캠페인 성과 분석 — 2축 분류(성과수준 × 지표정합성)
# =====================================================================

CAMPAIGN_QUERY = """
WITH send_base AS (
  SELECT s.send_id, s.channel, s.crm_customer_id, s.send_time::timestamp AS send_time,
         MAX(CASE WHEN e.event_type = 'CLICK' THEN 1 ELSE 0 END) AS clicked
  FROM raw.campaign_sends s
  LEFT JOIN raw.campaign_events e ON s.send_id = e.send_id
  WHERE s.send_status = 'SENT'
  GROUP BY s.send_id, s.channel, s.crm_customer_id, s.send_time
),
send_conv AS (
  SELECT sb.send_id, sb.channel, sb.clicked,
         MAX(CASE WHEN o.order_id IS NOT NULL THEN 1 ELSE 0 END) AS converted
  FROM send_base sb
  LEFT JOIN stg.crm_to_user_map m ON sb.crm_customer_id = m.crm_customer_id
  LEFT JOIN raw.orders o
    ON m.user_id = o.user_id
   AND o.payment_status = 'PAID'
   AND o.order_time::timestamp >= sb.send_time
   AND o.order_time::timestamp <= sb.send_time + INTERVAL '7 days'
  GROUP BY sb.send_id, sb.channel, sb.clicked
)
SELECT channel,
       COUNT(*)       AS sent,
       SUM(clicked)   AS clicks,
       SUM(converted) AS conversions,
       ROUND(SUM(clicked)   * 100.0 / COUNT(*), 1)                 AS ctr,
       ROUND(SUM(converted) * 100.0 / NULLIF(SUM(clicked), 0), 1)  AS cvr,
       ROUND(SUM(converted) * 100.0 / COUNT(*), 2)                 AS send_to_conv
FROM send_conv
GROUP BY channel
ORDER BY send_to_conv DESC;
"""


def df_to_text(df) -> str:
    lines = ["채널별 캠페인 성과:"]
    for _, row in df.iterrows():
        lines.append(
            f"- {row['channel']}: 발송 {row['sent']}, CTR {row['ctr']}%, "
            f"CVR {row['cvr']}%, 발송→전환 {row['send_to_conv']}%"
        )
    return "\n".join(lines)


def analyze_campaign_performance(data_text: str, model="claude-sonnet-4-5", max_tokens=2500) -> str:
    """캠페인 성과 데이터를 2축(성과수준×지표정합성)으로 분류하고 대응 제안을 생성."""
    prompt = f"""당신은 마케팅 성과 분석가입니다.

아래 캠페인 성과 데이터를 분석하세요:
{data_text}

## 분석 규칙 (반드시 준수)
- 주어진 데이터에 있는 숫자만 근거로 사용하세요.
- 데이터에 없는 정보(고객 유형, 광고 소재 등)를 추측하지 마세요.
- 원인이 추정일 경우 "[추정]"이라 명시하고, 데이터로 확인 불가함을 밝히세요.

## 1단계 - 상황 분류 (두 축으로 각각 판단)
축1) 성과 수준 — 발송→전환이 평균 대비: 우수 / 정상 / 저조
축2) 지표 정합성 — CTR 순위와 CVR 순위 비교: 정합 / 역전
각 채널을 "축1-축2" 조합으로 표시하세요.

## 2단계 - 채널별 분석
핵심 지표(평균 대비 %) / 원인([사실]/[추정] 구분) / 대응 제안

## 출력 지침
- 각 채널당 핵심 발견 2~3개, 대응 제안 2~3개로 제한. 이모지·반복 설명 자제. 표 우선.

## 출력 형식
1) "분류" 섹션: 채널 | 발송→전환(평균대비%) | 축1-축2 분류  표
2) "채널별 분석" 섹션: 채널별 표 또는 짧은 불릿"""

    message = client.messages.create(
        model=model, max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text


# =====================================================================
# 2. 구매 퍼널 분석 — 병목 탐지 + 개선 시뮬레이션
# =====================================================================

FUNNEL_QUERY = """
WITH user_funnel AS (
  SELECT user_id,
    MAX(CASE WHEN event_type = 'product_view'   THEN 1 ELSE 0 END) AS reached_view,
    MAX(CASE WHEN event_type = 'add_to_cart'    THEN 1 ELSE 0 END) AS reached_cart,
    MAX(CASE WHEN event_type = 'begin_checkout' THEN 1 ELSE 0 END) AS reached_checkout
  FROM raw.web_events
  WHERE user_id IS NOT NULL AND user_id != ''
  GROUP BY user_id
)
SELECT
  SUM(reached_view) AS view_users,
  SUM(reached_cart) AS cart_users,
  SUM(reached_checkout) AS checkout_users
FROM user_funnel;
"""


def funnel_to_text(df) -> str:
    view, cart, checkout = df['view_users'][0], df['cart_users'][0], df['checkout_users'][0]
    return f"""구매 퍼널 데이터 (로그인 유저 기준):
- 상품조회(view): {view:,}명
- 장바구니(cart): {cart:,}명 (조회 대비 {round(cart/view*100,1)}%)
- 결제시작(checkout): {checkout:,}명 (장바구니 대비 {round(checkout/cart*100,1)}%)"""


def analyze_funnel(data_text: str, model="claude-sonnet-4-5", max_tokens=1500) -> str:
    """단계별 이탈률을 비교해 병목을 찾고 개선 효과를 시뮬레이션."""
    prompt = f"""당신은 프로덕트/그로스 분석가입니다.

아래 구매 퍼널 데이터를 분석하세요:
{data_text}

## 분석 규칙
- 주어진 데이터의 숫자만 근거로 사용. 추정은 [추정]으로 명시, 데이터로 확인 불가함을 밝히세요.

## 1단계 - 병목 탐지
- 단계별 이탈률을 비교해 최대 낙폭 구간을 배수로 제시하세요.

## 2단계 - 병목 구간 분석
- 왜 문제인지 [사실] / 가능한 원인 [추정] / 개선 시 기대 효과(추가 전환 인원)

## 출력 형식
1) "병목 진단" 표, 2) "최우선 개선 대상" 섹션 (원인·개선방안·기대효과)"""

    message = client.messages.create(
        model=model, max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text


# =====================================================================
# 3. 리텐션 분석 — 시계열 패턴(plateau) 진단
#    * 핵심 교훈: "감소율" 파생 컬럼을 추가해야 AI가 표면적 착시 없이
#      "충성 코어층 부재"를 검증된 결론으로 도출할 수 있었음.
# =====================================================================

RETENTION_QUERY = """
WITH first_order AS (
  SELECT user_id, DATE_TRUNC('month', MIN(order_time::timestamp)) AS cohort_month
  FROM raw.orders
  WHERE user_id IS NOT NULL AND user_id != '' AND payment_status = 'PAID'
  GROUP BY user_id
),
order_with_month AS (
  SELECT o.user_id, f.cohort_month,
    DATE_PART('year',  AGE(DATE_TRUNC('month', o.order_time::timestamp), f.cohort_month)) * 12
  + DATE_PART('month', AGE(DATE_TRUNC('month', o.order_time::timestamp), f.cohort_month)) AS month_number
  FROM raw.orders o
  JOIN first_order f ON o.user_id = f.user_id
  WHERE o.user_id IS NOT NULL AND o.user_id != '' AND o.payment_status = 'PAID'
),
cohort_counts AS (
  SELECT cohort_month, month_number, COUNT(DISTINCT user_id) AS active_users
  FROM order_with_month GROUP BY cohort_month, month_number
),
cohort_size AS (
  SELECT cohort_month, active_users AS base_size FROM cohort_counts WHERE month_number = 0
)
SELECT c.month_number,
       ROUND(AVG(c.active_users * 100.0 / s.base_size), 1) AS avg_retention_pct
FROM cohort_counts c
JOIN cohort_size s ON c.cohort_month = s.cohort_month
WHERE c.month_number BETWEEN 0 AND 6
GROUP BY c.month_number
ORDER BY c.month_number;
"""


def retention_to_text(df) -> str:
    """잔존율뿐 아니라 '전월 대비 감소율'까지 계산해 제공 — AI가 표면적 착시 없이
    plateau 유무를 검증하게 만드는 핵심 장치."""
    lines = ["월별 코호트 리텐션 (m0=첫 구매월):"]
    prev = None
    for _, row in df.iterrows():
        m, ret = int(row['month_number']), row['avg_retention_pct']
        if prev is None:
            lines.append(f"- m{m}: {ret}%")
        else:
            decay = round((ret - prev) / prev * 100, 1)
            lines.append(f"- m{m}: {ret}% (전월 대비 감소율 {decay}%)")
        prev = ret
    return "\n".join(lines)


def analyze_retention(data_text: str, model="claude-sonnet-4-5", max_tokens=1500) -> str:
    """시계열 패턴(낙폭, 역전, plateau 여부)을 진단."""
    prompt = f"""당신은 그로스/리텐션 분석가입니다.

아래 월별 코호트 리텐션 데이터를 분석하세요:
{data_text}

## 분석 규칙
- 주어진 숫자만 근거로 사용. 원인 추정은 [추정]으로 명시.
- m6가 마지막 관측 시점입니다. 이후 데이터가 없으므로 plateau 형성 여부를
  단정하지 말고, 제공된 감소율 추이로만 판단하세요.

## 1단계 - 패턴 진단
1. 월차 간 최대 낙폭 구간
2. 순서 역전 지점 여부
3. 감소율이 0에 수렴(plateau)하는지, 지속 유지(코어 없음)되는지

## 2단계 - 해석
최대 이탈 구간의 의미, plateau 유무에 따른 충성 코어층 존재/부재 판단

## 출력 형식
1) "월차별 변화" 표, 2) "핵심 진단" 섹션"""

    message = client.messages.create(
        model=model, max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text


# =====================================================================
# 실행 예시
# =====================================================================
if __name__ == "__main__":
    # 캠페인
    df = pd.read_sql(CAMPAIGN_QUERY, conn)
    print(analyze_campaign_performance(df_to_text(df)))

    # 퍼널
    df = pd.read_sql(FUNNEL_QUERY, conn)
    print(analyze_funnel(funnel_to_text(df)))

    # 리텐션
    df = pd.read_sql(RETENTION_QUERY, conn)
    print(analyze_retention(retention_to_text(df)))

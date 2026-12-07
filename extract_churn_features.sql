WITH billing_summary AS (
    SELECT
        customer_id,
        COUNT(*) AS total_invoices,
        SUM(amount) AS total_spend,
        AVG(amount) AS avg_monthly_bill,
        SUM(CASE WHEN payment_status = 'late' THEN 1 ELSE 0 END) AS late_payments,
        FIRST_VALUE(amount) OVER (
            PARTITION BY customer_id
            ORDER BY billing_date DESC
        ) AS last_bill_amount,
        FIRST_VALUE(amount) OVER (
            PARTITION BY customer_id
            ORDER BY billing_date ASC
        ) AS first_bill_amount
    FROM billing
    WHERE billing_date < '2026-10-01'
    GROUP BY customer_id, amount, billing_date
),
billing_agg AS (
    SELECT
        customer_id,
        MAX(total_invoices) AS total_invoices,
        MAX(total_spend) AS total_spend,
        AVG(avg_monthly_bill) AS avg_monthly_bill,
        MAX(late_payments) AS late_payments,
        MAX(last_bill_amount) - MAX(first_bill_amount) AS bill_delta
    FROM billing_summary
    GROUP BY customer_id
),
usage_agg AS (
    SELECT
        customer_id,
        COUNT(*) AS active_sessions_90d,
        AVG(session_minutes) AS avg_session_minutes,
        DATEDIFF('2026-10-01', MAX(activity_date)) AS days_since_last_login
    FROM usage_logs
    WHERE activity_date >= DATE_SUB('2026-10-01', INTERVAL 90 DAY)
      AND activity_date < '2026-10-01'
    GROUP BY customer_id
)
SELECT
    c.customer_id,
    c.contract_type,
    c.region,
    DATEDIFF('2026-10-01', c.signup_date) AS tenure_days,
    COALESCE(b.total_invoices, 0) AS total_invoices,
    COALESCE(b.total_spend, 0) AS total_spend,
    b.avg_monthly_bill,
    COALESCE(b.late_payments, 0) AS late_payments,
    COALESCE(b.bill_delta, 0) AS bill_delta,
    COALESCE(u.active_sessions_90d, 0) AS active_sessions_90d,
    u.avg_session_minutes,
    COALESCE(u.days_since_last_login, 999) AS days_since_last_login,
    c.churned AS target_churn
FROM customers c
LEFT JOIN billing_agg b ON c.customer_id = b.customer_id
LEFT JOIN usage_agg u ON c.customer_id = u.customer_id
WHERE c.signup_date < '2026-10-01';
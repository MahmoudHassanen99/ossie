from pathlib import Path

import yaml

from metric_dag import validate_metric_dag
from validate import validate_semantic_model


def test_valid_three_level_derived_chain():
    model = yaml.safe_load("""
    name: ecommerce_metrics
    metrics:
      - name: gross_revenue
        hidden: true
        expression:
          sql: "SUM(orders.gross_amount)"
      - name: total_cost
        hidden: true
        expression:
          sql: "SUM(orders.cost_amount)"
      - name: net_profit
        expression:
          sql: "${gross_revenue} - ${total_cost}"
      - name: profit_margin_pct
        expression:
          sql: "${net_profit} / NULLIF(${gross_revenue}, 0)"
    """)
    result = validate_metric_dag(model)
    assert result.is_valid is True
    assert result.errors == []
    assert result.evaluation_order.index("gross_revenue") < result.evaluation_order.index("net_profit")
    assert result.evaluation_order.index("total_cost") < result.evaluation_order.index("net_profit")
    assert result.evaluation_order.index("net_profit") < result.evaluation_order.index("profit_margin_pct")


def test_valid_diamond_dependency_graph():
    """Shared base metric feeding two intermediate metrics that merge into one KPI."""
    model = yaml.safe_load("""
    name: diamond_model
    metrics:
      - name: active_users
        expression:
          sql: "COUNT(DISTINCT user_id)"
      - name: total_orders
        expression:
          sql: "COUNT(order_id)"
      - name: orders_per_user
        expression:
          sql: "${total_orders} / NULLIF(${active_users}, 0)"
      - name: total_revenue
        expression:
          sql: "SUM(amount)"
      - name: arpu
        expression:
          sql: "${total_revenue} / NULLIF(${active_users}, 0)"
      - name: revenue_per_order_weighted
        expression:
          sql: "${arpu} / NULLIF(${orders_per_user}, 0)"
    """)
    result = validate_metric_dag(model)
    assert result.is_valid is True
    assert result.evaluation_order[-1] == "revenue_per_order_weighted"


def test_direct_self_cycle_rejected():
    model = yaml.safe_load("""
    name: self_cycle
    metrics:
      - name: recursive_metric
        expression:
          sql: "${recursive_metric} + 1"
    """)
    result = validate_metric_dag(model)
    assert result.is_valid is False
    assert any("cannot reference itself directly" in err for err in result.errors)


def test_transitive_three_node_cycle_rejected():
    model = yaml.safe_load("""
    name: transitive_cycle
    metrics:
      - name: metric_a
        expression:
          sql: "${metric_b} * 2"
      - name: metric_b
        expression:
          sql: "${metric_c} + 10"
      - name: metric_c
        expression:
          sql: "${metric_a} / 5"
    """)
    result = validate_metric_dag(model)
    assert result.is_valid is False
    assert any("metric_a -> metric_b -> metric_c -> metric_a" in err for err in result.errors)


def test_undefined_metric_reference_rejected():
    model = yaml.safe_load("""
    name: broken_ref
    metrics:
      - name: net_margin
        expression:
          sql: "${gross_profit} / ${non_existent_revenue}"
      - name: gross_profit
        expression:
          sql: "SUM(profit)"
    """)
    result = validate_metric_dag(model)
    assert result.is_valid is False
    assert any("undefined metric '${non_existent_revenue}'" in err for err in result.errors)


def test_dataset_scope_cannot_reference_model_scope():
    model = yaml.safe_load("""
    name: scope_leak
    datasets:
      - name: orders
        metrics:
          - name: bad_dataset_metric
            expression:
              sql: "${global_model_kpi} * 0.1"
    metrics:
      - name: global_model_kpi
        expression:
          sql: "SUM(orders.amount)"
    """)
    result = validate_metric_dag(model)
    assert result.is_valid is False
    expected_msg = "dataset-scoped metric 'orders.bad_dataset_metric' cannot reference model-scoped metric"
    assert any(expected_msg in err for err in result.errors)


def test_existing_tpcds_example_passes_cleanly():
    tpcds_path = Path("examples/tpcds_semantic_model.yaml")
    if tpcds_path.exists():
        model = yaml.safe_load(tpcds_path.read_text(encoding="utf-8"))
        result = validate_metric_dag(model)
        assert result.is_valid is True


def test_ambiguous_unqualified_metric_reference_rejected():
    model = yaml.safe_load("""
    name: ambiguous_refs
    datasets:
      - name: orders
        metrics:
          - name: revenue
            expression:
              sql: "SUM(amount)"
      - name: subscriptions
        metrics:
          - name: revenue
            expression:
              sql: "SUM(mrr)"
    metrics:
      - name: combined_revenue
        expression:
          sql: "${revenue} * 1.1"
    """)
    result = validate_metric_dag(model)
    assert result.is_valid is False
    assert any("ambiguous reference '${revenue}'" in err for err in result.errors)


def test_sql_comments_and_string_literals_ignored():
    model = yaml.safe_load("""
    name: comments_and_literals
    metrics:
      - name: base_sales
        expression:
          sql: "SUM(sales)"
      - name: annotated_sales
        expression:
          sql: |
            -- Ignore ${non_existent_in_line_comment}
            /* Ignore ${non_existent_in_block_comment} */
            CASE WHEN tag = '${non_existent_in_literal}' THEN ${base_sales} ELSE 0 END
    """)
    result = validate_metric_dag(model)
    assert result.is_valid is True
    assert result.dependency_graph["annotated_sales"] == ["base_sales"]
    assert "annotated_sales" in result.dependency_tree


def test_cross_dialect_dependency_mismatch_rejected():
    model = yaml.safe_load("""
    name: dialect_drift
    metrics:
      - name: gross_sales
        expression:
          sql: "SUM(gross)"
      - name: net_sales
        expression:
          sql: "SUM(net)"
      - name: adjusted_kpi
        expression:
          sql: "${net_sales} * 0.9"
          nonportable_dialects:
            - dialect: CLICKHOUSE
              expression: "${gross_sales} * 0.9"
    """)
    result = validate_metric_dag(model)
    assert result.is_valid is False
    assert any("references different upstream metrics across dialects" in err for err in result.errors)


def test_agg_dataset_metric_dependency_tree():
    model = yaml.safe_load("""
    name: agg_tree_model
    datasets:
      - name: orders
        fields:
          - name: amount
            data_type: Decimal
        metrics:
          - name: net_sales
            expression:
              sql: "SUM(amount)"
    metrics:
      - name: total_net_sales
        expression:
          sql: "AGG(orders.net_sales)"
    """)
    result = validate_metric_dag(model)
    assert result.is_valid is True
    assert result.dependency_graph["total_net_sales"] == ["orders.net_sales"]
    assert result.evaluation_order == ["orders.net_sales", "total_net_sales"]
    assert result.dependency_tree == {"total_net_sales": {"orders.net_sales": {}}}


def test_validate_semantic_model_surfaces_dag_errors():
    model = yaml.safe_load("""
    name: integrated_cycle_check
    datasets:
      - name: orders
        fields:
          - name: amount
            data_type: Decimal
    metrics:
      - name: m_one
        expression:
          sql: "${m_two} + 1"
      - name: m_two
        expression:
          sql: "${m_one} + 1"
    """)
    errors = validate_semantic_model(model)
    assert any(err.startswith("[DAG] Cycle error:") for err in errors)


def test_dataset_scope_cannot_reference_other_dataset_metric():
    model = yaml.safe_load("""
    name: cross_dataset_scope_leak
    datasets:
      - name: orders
        metrics:
          - name: bad_cross_ds_metric
            expression:
              sql: "${customers.ltv} * 0.05"
      - name: customers
        metrics:
          - name: ltv
            expression:
              sql: "SUM(lifetime_spend)"
    """)
    result = validate_metric_dag(model)
    assert result.is_valid is False
    expected_msg = (
        "dataset-scoped metric 'orders.bad_cross_ds_metric' cannot reference metric 'customers.ltv' from another dataset"
    )
    assert any(expected_msg in err for err in result.errors)

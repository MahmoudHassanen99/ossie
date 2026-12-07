import re
from dataclasses import dataclass, field
from typing import Any

# Matches ${metric_name} or ${dataset.metric_name}
METRIC_REF_PATTERN = re.compile(r"\$\{([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)?)\}")

# Matches model-level AGG(dataset.metric) references from Ossie 0.3.0
AGG_REF_PATTERN = re.compile(r"\bAGG\s*\(\s*([a-zA-Z_][a-zA-Z0-9_]*\.[a-zA-Z_][a-zA-Z0-9_]*)\s*\)", re.IGNORECASE)

# Strips -- line comments, /* block comments */, and 'single-quoted' SQL literals
SQL_NOISE_PATTERN = re.compile(r"--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'")


@dataclass
class DagValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    dependency_graph: dict[str, list[str]] = field(default_factory=dict)
    evaluation_order: list[str] = field(default_factory=list)
    dependency_tree: dict[str, Any] = field(default_factory=dict)


def _strip_sql_noise(sql_text: str) -> str:
    """Remove SQL comments and single-quoted literals before reference scanning."""
    return SQL_NOISE_PATTERN.sub(" ", sql_text)


def _collect_metrics(
    model: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Collect model-scoped and dataset-scoped metrics into lookup registries.

    Returns a tuple of:
      - exact_registry: keyed by qualified name ('metric' or 'dataset.metric')
      - short_name_index: keyed by unqualified metric name -> matching metadata list
    """
    exact_registry: dict[str, dict[str, Any]] = {}
    short_name_index: dict[str, list[dict[str, Any]]] = {}

    for metric in model.get("metrics") or []:
        if not isinstance(metric, dict):
            continue
        name = metric.get("name")
        if isinstance(name, str) and name:
            meta = {
                "qualified_name": name,
                "scope": "model",
                "dataset": None,
                "raw": metric,
            }
            exact_registry[name] = meta
            short_name_index.setdefault(name, []).append(meta)

    for dataset in model.get("datasets") or []:
        if not isinstance(dataset, dict):
            continue
        ds_name = dataset.get("name")
        if not isinstance(ds_name, str) or not ds_name:
            continue
        for metric in dataset.get("metrics") or []:
            if not isinstance(metric, dict):
                continue
            m_name = metric.get("name")
            if isinstance(m_name, str) and m_name:
                qualified = f"{ds_name}.{m_name}"
                meta = {
                    "qualified_name": qualified,
                    "scope": "dataset",
                    "dataset": ds_name,
                    "raw": metric,
                }
                exact_registry[qualified] = meta
                short_name_index.setdefault(m_name, []).append(meta)

    return exact_registry, short_name_index


def _extract_references_by_source(
    metric_obj: dict[str, Any],
    scope: str,
) -> list[tuple[str, list[str], list[str]]]:
    """Extract ${...} template refs and model-level AGG(...) refs per SQL source."""
    sources: list[tuple[str, str]] = []
    expr_block = metric_obj.get("expression") or {}
    if not isinstance(expr_block, dict):
        return []

    if isinstance(expr_block.get("sql"), str):
        sources.append(("sql", expr_block["sql"]))

    for key in ("nonportable_dialects", "dialects"):
        for idx, dialect_entry in enumerate(expr_block.get(key) or []):
            if not isinstance(dialect_entry, dict):
                continue
            sql_text = dialect_entry.get("expression")
            if isinstance(sql_text, str):
                label = dialect_entry.get("dialect") or f"{key}[{idx}]"
                sources.append((label, sql_text))

    extracted: list[tuple[str, list[str], list[str]]] = []
    for label, raw_sql in sources:
        cleaned_sql = _strip_sql_noise(raw_sql)

        template_refs: list[str] = []
        seen_templates: set[str] = set()
        for match in METRIC_REF_PATTERN.findall(cleaned_sql):
            if match not in seen_templates:
                seen_templates.add(match)
                template_refs.append(match)

        agg_refs: list[str] = []
        if scope == "model":
            seen_aggs: set[str] = set()
            for match in AGG_REF_PATTERN.findall(cleaned_sql):
                if match not in seen_aggs:
                    seen_aggs.add(match)
                    agg_refs.append(match)

        extracted.append((label, template_refs, agg_refs))

    return extracted


def _resolve_reference(
    ref: str,
    caller_meta: dict[str, Any],
    exact_registry: dict[str, dict[str, Any]],
    short_name_index: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve a ${...} reference and return (target_meta, error_message)."""
    caller_name = caller_meta["qualified_name"]

    if "." in ref:
        target = exact_registry.get(ref)
        if target is None:
            return None, f"[DAG] Reference error: metric '{caller_name}' references undefined metric '${{{ref}}}'."
        return target, None

    # Local dataset preference for dataset-scoped metrics
    if caller_meta["scope"] == "dataset":
        local_candidate = f"{caller_meta['dataset']}.{ref}"
        if local_candidate in exact_registry:
            return exact_registry[local_candidate], None

    matches = short_name_index.get(ref, [])
    if not matches:
        return None, f"[DAG] Reference error: metric '{caller_name}' references undefined metric '${{{ref}}}'."
    if len(matches) > 1:
        candidates = ", ".join(m["qualified_name"] for m in matches)
        return None, (
            f"[DAG] Ambiguity error: metric '{caller_name}' uses ambiguous reference '${{{ref}}}' "
            f"(matches: {candidates}). Qualify it as '${{dataset.metric}}'."
        )

    return matches[0], None


def _build_nested_tree(graph: dict[str, list[str]]) -> dict[str, Any]:
    """Build a nested dependency tree for top-level derived/root metrics."""
    all_deps = {dep for deps in graph.values() for dep in deps}
    roots = [node for node in graph if node not in all_deps] or list(graph.keys())

    def expand(node: str, path: frozenset[str]) -> dict[str, Any]:
        if node in path:
            return {}
        next_path = path | {node}
        return {dep: expand(dep, next_path) for dep in graph.get(node, [])}

    return {root: expand(root, frozenset()) for root in roots}


def validate_metric_dag(model: dict[str, Any]) -> DagValidationResult:
    """Validate derived metric references and build a topological dependency tree.

    Performs five static validation checks:
      1. Unresolved and ambiguous metric references
      2. Cross-dialect dependency consistency
      3. Scope containment (dataset metrics cannot reference model or sibling dataset metrics)
      4. Direct self-references (A -> A) and transitive cycles via 3-color DFS
      5. Topological evaluation order and nested dependency tree output
    """
    if not isinstance(model, dict):
        return DagValidationResult(is_valid=True)

    exact_registry, short_name_index = _collect_metrics(model)
    errors: list[str] = []
    graph: dict[str, list[str]] = {}

    for q_name, meta in exact_registry.items():
        source_refs = _extract_references_by_source(meta["raw"], meta["scope"])
        resolved_deps: list[str] = []
        per_source_dep_sets: dict[str, set[str]] = {}

        for label, template_refs, agg_refs in source_refs:
            source_set: set[str] = set()

            for ref in template_refs:
                target_meta, err = _resolve_reference(ref, meta, exact_registry, short_name_index)
                if err:
                    if err not in errors:
                        errors.append(err)
                    continue

                assert target_meta is not None
                target_q_name = target_meta["qualified_name"]
                source_set.add(target_q_name)

                if meta["scope"] == "dataset":
                    if target_meta["scope"] == "model":
                        scope_err = (
                            f"[DAG] Scope error: dataset-scoped metric '{q_name}' cannot reference "
                            f"model-scoped metric '{target_q_name}'."
                        )
                        if scope_err not in errors:
                            errors.append(scope_err)
                    elif target_meta["dataset"] != meta["dataset"]:
                        scope_err = (
                            f"[DAG] Scope error: dataset-scoped metric '{q_name}' cannot reference "
                            f"metric '{target_q_name}' from another dataset."
                        )
                        if scope_err not in errors:
                            errors.append(scope_err)

                if target_q_name == q_name:
                    self_err = f"[DAG] Cycle error: metric '{q_name}' cannot reference itself directly."
                    if self_err not in errors:
                        errors.append(self_err)

                if target_q_name not in resolved_deps:
                    resolved_deps.append(target_q_name)

            # Resolve existing 0.3.0 AGG(dataset.metric) dependencies without duplicating
            # unknown-target diagnostics already reported by validate_metric_references.
            for agg_ref in agg_refs:
                target_meta = exact_registry.get(agg_ref)
                if target_meta is not None and target_meta["scope"] == "dataset":
                    target_q_name = target_meta["qualified_name"]
                    source_set.add(target_q_name)
                    if target_q_name not in resolved_deps:
                        resolved_deps.append(target_q_name)

            per_source_dep_sets[label] = source_set

        # Ensure portable `sql` and dialect overrides reference identical upstream metrics
        if len(per_source_dep_sets) > 1:
            unique_sets = {frozenset(s) for s in per_source_dep_sets.values()}
            if len(unique_sets) > 1:
                summary = "; ".join(f"{lbl}={sorted(deps)}" for lbl, deps in per_source_dep_sets.items())
                errors.append(
                    f"[DAG] Dialect mismatch: metric '{q_name}' references different upstream "
                    f"metrics across dialects ({summary})."
                )

        graph[q_name] = resolved_deps

    # 3-Color DFS for transitive cycles + post-order topological sort
    UNVISITED, VISITING, VISITED = 0, 1, 2
    state: dict[str, int] = dict.fromkeys(graph, UNVISITED)
    path_stack: list[str] = []
    topo_order: list[str] = []
    reported_cycles: set[tuple[str, ...]] = set()

    def dfs(node: str) -> None:
        state[node] = VISITING
        path_stack.append(node)

        for dep in graph.get(node, []):
            if dep not in state:
                continue
            if state[dep] == VISITING:
                cycle_start = path_stack.index(dep)
                cycle_path = path_stack[cycle_start:] + [dep]
                cycle_key = tuple(cycle_path)
                if cycle_key not in reported_cycles and len(cycle_path) > 2:
                    reported_cycles.add(cycle_key)
                    errors.append(f"[DAG] Cycle error: circular metric dependency detected: {' -> '.join(cycle_path)}")
            elif state[dep] == UNVISITED:
                dfs(dep)

        path_stack.pop()
        state[node] = VISITED
        topo_order.append(node)

    for node in graph:
        if state[node] == UNVISITED:
            dfs(node)

    is_valid = len(errors) == 0
    return DagValidationResult(
        is_valid=is_valid,
        errors=errors,
        dependency_graph=graph,
        evaluation_order=topo_order if is_valid else [],
        dependency_tree=_build_nested_tree(graph) if is_valid else {},
    )

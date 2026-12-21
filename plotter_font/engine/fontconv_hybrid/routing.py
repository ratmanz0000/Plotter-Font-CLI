"""Pen-down routing for fitted centerline edges.

The router changes only edge order and orientation. It never changes edge
geometry and never adds a synthetic connector, so branch crossings remain
explicit while pen-up travel is reduced.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, radians
from collections.abc import Sequence

from ._geom import dist, path_len, unit

Point = tuple[float, float]
Stroke = list[Point]


@dataclass
class GraphEdge:
    edge_id: int
    points: Stroke
    start_node: int
    end_node: int
    start_point: Point | None = None
    end_point: Point | None = None


@dataclass
class RoutedStroke:
    edge_ids: list[int]
    points: Stroke
    start_node: int
    end_node: int


def _distance(a: Point, b: Point) -> float:
    return dist(a, b)


def _endpoint_inward(points: Stroke, at_start: bool) -> Point:
    """Return the direction from an endpoint into its stroke."""
    if at_start:
        a, b = points[0], points[1]
    else:
        a, b = points[-1], points[-2]
    return unit(b[0] - a[0], b[1] - a[1])


def _facing_endpoint(
    point: Point,
    inward: Point,
    node: Point,
    node_directions: Sequence[Point],
    min_facing: float,
) -> bool:
    """Check whether a non-identical endpoint can join an existing node."""
    dx, dy = node[0] - point[0], node[1] - point[1]
    distance = (dx * dx + dy * dy) ** 0.5
    if distance <= 1e-9:
        return True
    # A fragment's tangent points from its endpoint back into the fragment,
    # therefore it must point away from the prospective shared node.
    from_node = (-dx / distance, -dy / distance)
    if inward[0] * from_node[0] + inward[1] * from_node[1] < min_facing:
        return False
    toward_node_in_fragment = (-from_node[0], -from_node[1])
    return any(
        direction[0] * toward_node_in_fragment[0]
        + direction[1] * toward_node_in_fragment[1]
        >= min_facing
        for direction in node_directions
    )


def label_graph_edges(
    strokes: Sequence[Stroke],
    *,
    endpoint_tol: float,
    min_endpoint_facing: float = 0.35,
) -> list[GraphEdge]:
    """Attach stable node IDs to raw skeleton edges.

    Exact endpoint matches are always shared. For endpoints that are merely
    close, require both strokes to point into the same node. This prevents
    proximity-only merging of parallel or independent fragments while still
    allowing small raster gaps to become one graph node.
    """
    nodes: list[Point] = []
    node_directions: list[list[Point]] = []
    edges: list[GraphEdge] = []
    for edge_id, source in enumerate(strokes):
        points = list(source)
        if len(points) < 2:
            continue
        endpoint_data = (
            (points[0], _endpoint_inward(points, True)),
            (points[-1], _endpoint_inward(points, False)),
        )
        endpoint_nodes: list[int] = []
        for point, inward in endpoint_data:
            node_id = None
            matches: list[tuple[float, int]] = []
            for candidate_id, node in enumerate(nodes):
                if _distance(point, node) > endpoint_tol:
                    continue
                if _facing_endpoint(
                    point,
                    inward,
                    node,
                    node_directions[candidate_id],
                    min_endpoint_facing,
                ):
                    matches.append((_distance(point, node), candidate_id))
            if matches:
                node_id = min(matches)[1]
            if node_id is None:
                nodes.append(point)
                node_directions.append([inward])
                node_id = len(nodes) - 1
            else:
                node_directions[node_id].append(inward)
            endpoint_nodes.append(node_id)
        start_node, end_node = endpoint_nodes
        edges.append(
            GraphEdge(
                edge_id,
                points,
                start_node,
                end_node,
                nodes[start_node],
                nodes[end_node],
            )
        )
    return edges


def _other_node(edge: GraphEdge, node_id: int) -> int:
    return edge.end_node if edge.start_node == node_id else edge.start_node


def _outgoing_vector(edge: GraphEdge, node_id: int) -> Point:
    if node_id == edge.start_node:
        a, b = edge.points[0], edge.points[1]
    else:
        a, b = edge.points[-1], edge.points[-2]
    return unit(b[0] - a[0], b[1] - a[1])


def _incoming_vector(edge: GraphEdge, node_id: int, reversed_edge: bool) -> Point:
    """Direction of travel into node after traversing edge."""
    if reversed_edge:
        a, b = edge.points[1], edge.points[0]
    else:
        a, b = edge.points[-2], edge.points[-1]
    return unit(b[0] - a[0], b[1] - a[1])


def _turn_angle(incoming: Point, outgoing: Point) -> float:
    dot = max(-1.0, min(1.0, incoming[0] * outgoing[0] + incoming[1] * outgoing[1]))
    return acos(dot)


def _oriented_edge(edge: GraphEdge, from_node: int) -> tuple[GraphEdge, bool]:
    if edge.start_node == from_node:
        return edge, False
    return edge, True


def _adjacency(edges: Sequence[GraphEdge]) -> dict[int, list[int]]:
    adjacency: dict[int, list[int]] = {}
    for edge in edges:
        adjacency.setdefault(edge.start_node, []).append(edge.edge_id)
        adjacency.setdefault(edge.end_node, []).append(edge.edge_id)
    return adjacency


def _connected_component(
    start_node: int,
    adjacency: dict[int, list[int]],
    edges_by_id: dict[int, GraphEdge],
) -> tuple[set[int], set[int]]:
    nodes = {start_node}
    edge_ids: set[int] = set()
    pending = [start_node]
    while pending:
        node_id = pending.pop()
        for edge_id in adjacency.get(node_id, ()):
            if edge_id in edge_ids:
                continue
            edge_ids.add(edge_id)
            other = _other_node(edges_by_id[edge_id], node_id)
            if other not in nodes:
                nodes.add(other)
                pending.append(other)
    return nodes, edge_ids


def _choose_next_edge(
    node_id: int,
    incoming_edge: GraphEdge | None,
    incoming_reversed: bool,
    adjacency: dict[int, list[int]],
    edges_by_id: dict[int, GraphEdge],
    unused: set[int],
    max_turn_deg: float,
) -> tuple[int, bool] | None:
    candidates: list[tuple[float, float, int, bool]] = []
    for edge_id in adjacency.get(node_id, ()):
        if edge_id not in unused:
            continue
        edge = edges_by_id[edge_id]
        oriented, reversed_edge = _oriented_edge(edge, node_id)
        if incoming_edge is None:
            turn = 0.0
        else:
            incoming = _incoming_vector(incoming_edge, node_id, incoming_reversed)
            outgoing = _outgoing_vector(oriented, node_id)
            turn = _turn_angle(incoming, outgoing)
        length = path_len(edge.points)
        candidates.append((turn, -length, edge_id, reversed_edge))
    if not candidates:
        return None
    preferred = [candidate for candidate in candidates if candidate[0] <= radians(max_turn_deg)]
    if preferred:
        candidates = preferred
    _, _, edge_id, reversed_edge = min(candidates)
    return edge_id, reversed_edge


def _join_route(
    route: Sequence[tuple[int, bool]],
    edges_by_id: dict[int, GraphEdge],
) -> tuple[RoutedStroke | None, list[tuple[int, bool]]]:
    """Join consecutive edges into one pen-down route.

    Returns ``(joined, tail)``. If edges up to some point can be joined exactly
    (shared node endpoint), ``joined`` is the resulting route and ``tail`` is
    the list of remaining choices that could not be connected without drawing
    a synthetic connector. ``joined`` is ``None`` only when no edge could be
    committed. This split keeps every edge covered instead of raising and
    losing the whole glyph.
    """
    points: Stroke = []
    joined_choices: list[tuple[int, bool]] = []
    first_edge = edges_by_id[route[0][0]]
    current_node = first_edge.end_node if route[0][1] else first_edge.start_node
    for edge_id, reversed_edge in route:
        edge = edges_by_id[edge_id]
        edge_points = list(reversed(edge.points)) if reversed_edge else list(edge.points)
        if not points:
            points.extend(edge_points)
        else:
            if _distance(points[-1], edge_points[0]) <= 1e-6:
                points.extend(edge_points[1:])
            else:
                # Canonical node endpoints should normally make a mismatch
                # impossible. Refuse to connect here — a synthetic connector
                # would create a hidden bridge — and let the caller re-route
                # the tail as a separate pen-up route.
                break
        joined_choices.append((edge_id, reversed_edge))
        current_node = edge.start_node if reversed_edge else edge.end_node
    if not joined_choices:
        return None, list(route)
    joined = RoutedStroke(
        edge_ids=[edge_id for edge_id, _ in joined_choices],
        points=points,
        start_node=(first_edge.end_node if joined_choices[0][1] else first_edge.start_node),
        end_node=current_node,
    )
    return joined, list(route[len(joined_choices):])


def _oriented_route(route: RoutedStroke, reversed_route: bool) -> RoutedStroke:
    if not reversed_route:
        return route
    return RoutedStroke(
        edge_ids=list(reversed(route.edge_ids)),
        points=list(reversed(route.points)),
        start_node=route.end_node,
        end_node=route.start_node,
    )


def _route_turn_angle(a: RoutedStroke, b: RoutedStroke) -> float:
    if len(a.points) < 2 or len(b.points) < 2:
        return 0.0
    ax = a.points[-1][0] - a.points[-2][0]
    ay = a.points[-1][1] - a.points[-2][1]
    bx = b.points[1][0] - b.points[0][0]
    by = b.points[1][1] - b.points[0][1]
    av = unit(ax, ay)
    bv = unit(bx, by)
    return _turn_angle(av, bv)


def _merge_routes_at_shared_nodes(
    routes: list[RoutedStroke],
    *,
    max_join_angle_deg: float = 75.0,
) -> list[RoutedStroke]:
    """Join routes only at exact nodes and within a safe tangent turn."""
    work = list(routes)
    while len(work) > 1:
        best: tuple[float, int, int, bool, bool] | None = None
        for i, first in enumerate(work):
            for j in range(i + 1, len(work)):
                second = work[j]
                for reverse_first in (False, True):
                    oriented_first = _oriented_route(first, reverse_first)
                    for reverse_second in (False, True):
                        oriented_second = _oriented_route(second, reverse_second)
                        if oriented_first.end_node != oriented_second.start_node:
                            continue
                        if _distance(oriented_first.points[-1], oriented_second.points[0]) > 1e-6:
                            continue
                        score = _route_turn_angle(oriented_first, oriented_second)
                        if score > radians(max_join_angle_deg):
                            continue
                        candidate = (score, i, j, reverse_first, reverse_second)
                        if best is None or candidate < best:
                            best = candidate
        if best is None:
            break
        _, i, j, reverse_first, reverse_second = best
        first = _oriented_route(work[i], reverse_first)
        second = _oriented_route(work[j], reverse_second)
        # Candidate selection guarantees exact endpoint identity. Never append
        # mismatched points here: that would draw a synthetic connector.
        points = first.points + second.points[1:]
        merged = RoutedStroke(
            edge_ids=first.edge_ids + second.edge_ids,
            points=points,
            start_node=first.start_node,
            end_node=second.end_node,
        )
        for index in sorted((i, j), reverse=True):
            work.pop(index)
        work.append(merged)
    return work


def route_graph_edges(
    edges: Sequence[GraphEdge],
    *,
    max_turn_deg: float = 75.0,
) -> list[RoutedStroke]:
    """Route every edge exactly once, without retrace or virtual edges."""
    if not edges:
        return []
    edges_by_id = {edge.edge_id: edge for edge in edges}
    adjacency = _adjacency(edges)
    unused = set(edges_by_id)
    routes: list[RoutedStroke] = []

    while unused:
        seed_edge = edges_by_id[min(unused)]
        component_nodes, component_edges = _connected_component(
            seed_edge.start_node, adjacency, edges_by_id
        )
        component_unused = unused & component_edges
        odd_nodes = sorted(
            node_id
            for node_id in component_nodes
            if len(adjacency.get(node_id, ())) % 2 == 1
        )
        start_node = next(
            (node_id for node_id in odd_nodes if any(edge_id in component_unused for edge_id in adjacency[node_id])),
            seed_edge.start_node,
        )
        # Hierholzer uses every edge in an Euler trail before starting another
        # route. The local turn preference only chooses among equivalent unused
        # edges; it no longer strands a branch because a greedy walk reached a
        # dead end too early.
        trail_unused = set(component_unused)
        stack_nodes = [start_node]
        stack_choices: list[tuple[int, bool]] = []
        reversed_trail: list[tuple[int, bool]] = []
        while stack_nodes:
            current_node = stack_nodes[-1]
            incoming_edge = edges_by_id[stack_choices[-1][0]] if stack_choices else None
            incoming_reversed = stack_choices[-1][1] if stack_choices else False
            choice = _choose_next_edge(
                current_node,
                incoming_edge,
                incoming_reversed,
                adjacency,
                edges_by_id,
                trail_unused,
                max_turn_deg,
            )
            if choice is None:
                stack_nodes.pop()
                if stack_choices:
                    reversed_trail.append(stack_choices.pop())
                continue
            edge_id, reversed_edge = choice
            trail_unused.remove(edge_id)
            edge = edges_by_id[edge_id]
            next_node = edge.start_node if reversed_edge else edge.end_node
            stack_choices.append(choice)
            stack_nodes.append(next_node)

        route = list(reversed(reversed_trail))
        if len(route) != len(component_unused):
            raise ValueError("Hierholzer trail did not cover the graph component")
        remaining = route
        while remaining:
            joined, tail = _join_route(remaining, edges_by_id)
            if joined is None:
                raise ValueError("Hierholzer could not commit an edge trail")
            routes.append(joined)
            if len(tail) == len(remaining):
                raise ValueError("Hierholzer made no progress while joining edges")
            remaining = tail
        unused.difference_update(component_unused)

    merged = _merge_routes_at_shared_nodes(routes, max_join_angle_deg=max_turn_deg)
    validate_route_coverage(edges, merged)
    return merged


def validate_route_coverage(
    edges: Sequence[GraphEdge],
    routes: Sequence[RoutedStroke],
) -> None:
    """Validate edge coverage and ensure routing added no connector geometry."""
    edge_by_id = {edge.edge_id: edge for edge in edges}
    used: list[int] = []

    for route in routes:
        current_node = route.start_node
        expected: Stroke = []
        for edge_id in route.edge_ids:
            if edge_id not in edge_by_id:
                raise ValueError(f"route references unknown edge {edge_id}")
            if edge_id in used:
                raise ValueError(f"edge {edge_id} is used more than once")
            edge = edge_by_id[edge_id]
            if edge.start_node == current_node:
                points = edge.points
                current_node = edge.end_node
            elif edge.end_node == current_node:
                points = list(reversed(edge.points))
                current_node = edge.start_node
            else:
                raise ValueError(f"route edge {edge_id} is disconnected")
            expected.extend(points if not expected else points[1:])
            used.append(edge_id)

        if current_node != route.end_node:
            raise ValueError("route end node does not match its edge sequence")
        if len(expected) != len(route.points) or any(
            _distance(a, b) > 1e-9 for a, b in zip(expected, route.points)
        ):
            raise ValueError("route contains geometry not present in its graph edges")

    if sorted(used) != sorted(edge_by_id):
        raise ValueError("routes do not cover every graph edge exactly once")

import networkx as nx
import math
from build_topology import load_graph, load_building_graph

def find_nearest_node(graph, node_data, x, y):
    """
    Find the node closest to the given (x, y) coordinates.
    """
    min_dist = float('inf')
    nearest_node = None
    
    for node_id, data in node_data.items():
        node_x = data['x']
        node_y = data['y']
        dist = math.sqrt((x - node_x)**2 + (y - node_y)**2)
        
        if dist < min_dist:
            min_dist = dist
            nearest_node = node_id
            
    return nearest_node, min_dist

def find_path(graph, start_node, end_node):
    """
    Find shortest path using A* algorithm.
    """
    try:
        path = nx.astar_path(graph, start_node, end_node, weight='weight')
        return path
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None

def find_best_start_node(graph, node_data, x, y, dest_node, top_k=3):
    """
    Find the best starting node by minimizing:
    Cost = Distance(User, Node) + ShortestPath(Node, Destination)
    
    Checks the top_k geometrically nearest nodes.
    """
    # 1. Get all nodes with distances
    candidates = []
    for node_id, data in node_data.items():
        node_x = data['x']
        node_y = data['y']
        dist = math.sqrt((x - node_x)**2 + (y - node_y)**2)
        candidates.append((node_id, dist))
    
    # 2. Sort by distance and take top K
    candidates.sort(key=lambda x: x[1])
    top_candidates = candidates[:top_k]
    
    best_node = None
    min_total_cost = float('inf')
    best_path = None
    
    # 3. Evaluate total cost for each candidate
    for node_id, user_dist in top_candidates:
        try:
            # Get path length from this node to destination
            path_len = nx.shortest_path_length(graph, source=node_id, target=dest_node, weight='weight')
            
            # Total cost
            total_cost = user_dist + path_len
            
            if total_cost < min_total_cost:
                min_total_cost = total_cost
                best_node = node_id
                # Pre-calculate path to avoid re-doing it later
                best_path = nx.shortest_path(graph, source=node_id, target=dest_node, weight='weight')
                
        except nx.NetworkXNoPath:
            continue
            
    return best_node, best_path

def get_node_by_name(node_data, name_query, floor_id=None, exact=False):
    """
    Search for a node by its name.
    By default this preserves old behavior and uses partial matching.
    """
    for node_id, data in node_data.items():
        if floor_id is not None and data.get('floor_id', data.get('floor')) != floor_id:
            continue

        node_name = data['name']
        matched = node_name == name_query if exact else name_query in node_name

        if matched:
            return node_id
    return None


def get_nodes_by_type(node_data, node_type, floor_id=None):
    """
    Filter nodes by type and optional floor.
    """
    matched = {}
    for node_id, data in node_data.items():
        if floor_id is not None and data.get('floor_id', data.get('floor')) != floor_id:
            continue
        if data.get('type') == node_type:
            matched[node_id] = data
    return matched


def get_nodes_for_floor(node_data, floor_id):
    """
    Return only nodes that belong to a given floor.
    """
    return {
        node_id: data
        for node_id, data in node_data.items()
        if data.get('floor_id', data.get('floor')) == floor_id
    }

def get_path_coordinates(node_data, path, scale=1.0):
    """
    Convert a list of node IDs to (x, y) coordinates for plotting.
    """
    coords = []
    for node_id in path:
        data = node_data[node_id]
        coords.append((data['x'] * scale, data['y'] * scale))
    return coords


def split_path_by_floor(node_data, path, scale=1.0):
    """
    Split a building-level path into floor-specific segments.
    """
    if not path:
        return []

    segments = []
    current_floor = None
    current_nodes = []

    for node_id in path:
        node_info = node_data[node_id]
        node_floor = node_info.get('floor_id', node_info.get('floor'))

        if current_floor is None:
            current_floor = node_floor
            current_nodes = [node_id]
            continue

        if node_floor == current_floor:
            current_nodes.append(node_id)
            continue

        segments.append({
            'floor_id': current_floor,
            'path': list(current_nodes),
            'coords': get_path_coordinates(node_data, current_nodes, scale=scale)
        })

        current_floor = node_floor
        current_nodes = [node_id]

    if current_nodes:
        segments.append({
            'floor_id': current_floor,
            'path': list(current_nodes),
            'coords': get_path_coordinates(node_data, current_nodes, scale=scale)
        })

    return segments


def find_multifloor_path(config_path, start_floor, start_x, start_y, destination_name, destination_floor=None, top_k=3):
    """
    Load the building graph from config and compute a path across floors.

    Returns:
        dict with graph, nodes, path, segments, start_node, destination_node
        or None if no valid route can be found.
    """
    graph, node_data, _ = load_building_graph(config_path)

    start_floor_nodes = get_nodes_for_floor(node_data, start_floor)
    if not start_floor_nodes:
        return None

    target_floor = destination_floor
    if target_floor is None:
        destination_node = get_node_by_name(node_data, destination_name)
    else:
        destination_node = get_node_by_name(node_data, destination_name, floor_id=target_floor)

    if destination_node is None:
        return None

    start_node, best_path = find_best_start_node(
        graph,
        start_floor_nodes,
        start_x,
        start_y,
        destination_node,
        top_k=top_k
    )

    if not best_path:
        return None

    return {
        'graph': graph,
        'nodes': node_data,
        'start_node': start_node,
        'destination_node': destination_node,
        'path': best_path,
        'segments': split_path_by_floor(node_data, best_path)
    }

def project_point_on_segment(p, a, b):
    px, py = p
    ax, ay = a
    bx, by = b
    
    # Vector AB
    dx = bx - ax
    dy = by - ay
    
    if dx == 0 and dy == 0:
        return a
        
    # Vector AP
    apx = px - ax
    apy = py - ay
    
    t = (apx * dx + apy * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    
    return (ax + t * dx, ay + t * dy)

def snap_to_path(x, y, path_coords):
    """
    Project (x, y) strictly onto the nearest segment of the navigation path 
    to prevent wandering into walls or outside corridors.
    """
    if not path_coords:
        return x, y
        
    if len(path_coords) == 1:
        return path_coords[0][0], path_coords[0][1]
        
    min_dist = float('inf')
    best_proj = (x, y)
    
    # Usually the user is at the start of the path, so checking the first 3 segments is enough
    # and prevents snapping to a different part of the map if the path loops around.
    segments_to_check = min(3, len(path_coords) - 1)
    
    for i in range(segments_to_check):
        a = path_coords[i]
        b = path_coords[i+1]
        proj = project_point_on_segment((x, y), a, b)
        
        dist = math.sqrt((x - proj[0])**2 + (y - proj[1])**2)
        if dist < min_dist:
            min_dist = dist
            best_proj = proj
            
    return float(best_proj[0]), float(best_proj[1])

if __name__ == "__main__":
    # Test block
    json_path = 'json_map/floor5.json'
    G, nodes = load_graph(json_path)
    
    # Test 1: Nearest Node
    test_x, test_y = 250, 300
    nearest, dist = find_nearest_node(G, nodes, test_x, test_y)
    print(f"Nearest node to ({test_x}, {test_y}) is {nearest} ({nodes[nearest]['name']}), dist: {dist:.2f}")
    
    # Test 2: Pathfinding
    start = nearest
    end = get_node_by_name(nodes, "509")
    
    if end:
        print(f"Calculating path from {nodes[start]['name']} to {nodes[end]['name']}...")
        path = find_path(G, start, end)
        if path:
            print(f"Path found: {[nodes[n]['name'] for n in path]}")
            coords = get_path_coordinates(nodes, path)
            print(f"Path coords: {coords}")
        else:
            print("No path found.")
    else:
        print("Target node not found.")

#!/usr/bin/env python3
"""
Spring Boot Emulator for Live HTTP Testing

This emulator loads route definitions from JSON files and serves them as HTTP endpoints.
It uses the same URL normalization and matching logic as the offline validation to ensure
comparable discovery rates.

Usage:
    python spring_boot_emulator.py --spring-data-dir /path/to/spring/routes --port 8080
"""

import json
import argparse
import logging
from pathlib import Path
from flask import Flask, request, jsonify
import threading
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def _split_url_path_and_query(url):
    """Split a URL into path and query components (query ignored for matching)."""
    if "?" in url:
        path, query = url.split("?", 1)
        return path, "?" + query
    return url, ""


def normalize_url(url):
    """Normalize a URL path for comparison: remove query string, leading/trailing slashes, lowercase."""
    path, _ = _split_url_path_and_query(url.strip())
    path = path.lower()
    if path.startswith("/"):
        path = path[1:]
    if path.endswith("/"):
        path = path[:-1]
    return path


def split_url_parts(url):
    """Split a URL into parts, treating variables as placeholders."""
    url = normalize_url(url)
    return [
        p if not (p.startswith("<") and p.endswith(">")) and not (p.startswith("{") and p.endswith("}")) else "<VAR>"
        for p in url.split("/")
    ]


def is_variable_part(part):
    """Check if a URL part is a variable placeholder."""
    return (part.startswith("<") and part.endswith(">")) or (part.startswith("{") and part.endswith("}"))


def url_exact_match(gen_url, ref_url):
    """Check if two URL paths match exactly, ignoring variable names but matching structure and variable positions."""
    gen_path, _ = _split_url_path_and_query(gen_url)
    ref_path, _ = _split_url_path_and_query(ref_url)

    gen_parts = split_url_parts(gen_path)
    ref_parts = split_url_parts(ref_path)

    if len(gen_parts) != len(ref_parts):
        return False

    for g, r in zip(gen_parts, ref_parts):
        if g == r:
            continue
        # If either part is a variable, they match
        if is_variable_part(g) or is_variable_part(r):
            continue
        return False

    return True


class SpringBootEmulator:
    """
    Spring Boot Emulator that loads route definitions and serves them as HTTP endpoints.
    """
    
    def __init__(self, spring_data_dir):
        self.spring_data_dir = Path(spring_data_dir)
        self.routes = {}  # repository -> list of routes
        self.flask_app = Flask(__name__)
        self.flask_app.logger.setLevel(logging.INFO)
        
        # Load all routes
        self._load_routes()
        
        # Setup Flask routes
        self._setup_flask_routes()
    
    def _load_routes(self):
        """Load route definitions from JSON files."""
        logger.info(f"Loading routes from {self.spring_data_dir}")
        
        json_files = list(self.spring_data_dir.glob("*.json"))
        logger.info(f"Found {len(json_files)} JSON files")
        
        total_routes = 0
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                repository = data.get('repository', json_file.stem)
                route_files = data.get('routeFiles', [])
                
                # Extract all routes from routeFiles
                routes = []
                for route_file in route_files:
                    for route in route_file.get('routes', []):
                        path = route.get('path', '')
                        method = route.get('method', 'GET')
                        if path:
                            routes.append({
                                'path': path,
                                'method': method.upper()
                            })
                
                if routes:
                    self.routes[repository] = routes
                    total_routes += len(routes)
                    logger.info(f"Loaded {len(routes)} routes from {repository}")
            
            except Exception as e:
                logger.error(f"Error loading {json_file}: {e}")
        
        logger.info(f"Total routes loaded: {total_routes} from {len(self.routes)} repositories")
    
    def _check_route_match(self, path, repository=None):
        """
        Check if a path matches any registered route.
        Uses the same matching logic as offline validation.
        
        Args:
            path: The path to check
            repository: Optional repository name to restrict search
            
        Returns:
            tuple: (matched: bool, matched_route: dict or None)
        """
        # Normalize the incoming path
        test_path = normalize_url(path)
        
        # Search in all repositories or specific one
        repos_to_check = [repository] if repository else self.routes.keys()
        
        for repo in repos_to_check:
            if repo not in self.routes:
                continue
            
            for route in self.routes[repo]:
                route_path = route['path']
                
                # Use exact match logic from offline validation
                if url_exact_match(test_path, route_path):
                    return True, route
        
        return False, None
    
    def _setup_flask_routes(self):
        """Setup Flask routes to handle all incoming requests."""
        
        # Register specific routes first (before catch-all)
        @self.flask_app.route('/health', methods=['GET'])
        def health_check():
            """Health check endpoint."""
            return jsonify({
                'status': 'healthy',
                'repositories': len(self.routes),
                'total_routes': sum(len(r) for r in self.routes.values())
            })
        
        @self.flask_app.route('/stats', methods=['GET'])
        def stats():
            """Get emulator statistics."""
            return jsonify({
                'repositories': {
                    repo: len(routes)
                    for repo, routes in self.routes.items()
                },
                'total_routes': sum(len(r) for r in self.routes.values())
            })
        
        # Register per-repository catch-all route
        @self.flask_app.route('/repo/<repo_name>/', defaults={'path': ''}, methods=['GET', 'POST', 'PUT', 'DELETE', 'PATCH'])
        @self.flask_app.route('/repo/<repo_name>/<path:path>', methods=['GET', 'POST', 'PUT', 'DELETE', 'PATCH'])
        def catch_repo(repo_name, path):
            """Repository-scoped catch-all route."""
            # Skip health and stats endpoints
            if path in ['health', 'stats']:
                return jsonify({'error': 'Method not allowed'}), 405
            
            # Add leading slash for consistency
            if not path.startswith('/'):
                path = '/' + path
            
            # Check if path matches a route in the specified repository
            matched, matched_route = self._check_route_match(path, repository=repo_name)
            
            if matched:
                logger.info(f"✓ MATCH [{repo_name}]: {path} -> {matched_route}")
                return jsonify({
                    'status': 'success',
                    'path': path,
                    'repository': repo_name,
                    'matched_route': matched_route
                }), 200
            else:
                logger.debug(f"✗ NO MATCH [{repo_name}]: {path}")
                return jsonify({
                    'status': 'not_found',
                    'path': path,
                    'repository': repo_name
                }), 404
        
        # Register global catch-all route last
        @self.flask_app.route('/', defaults={'path': ''}, methods=['GET', 'POST', 'PUT', 'DELETE', 'PATCH'])
        @self.flask_app.route('/<path:path>', methods=['GET', 'POST', 'PUT', 'DELETE', 'PATCH'])
        def catch_all(path):
            """Catch-all route that checks if path matches any registered route."""
            # Skip health and stats endpoints
            if path in ['health', 'stats']:
                return jsonify({'error': 'Method not allowed'}), 405
            
            # Add leading slash for consistency
            if not path.startswith('/'):
                path = '/' + path
            
            # Optionally restrict to a single repository via query string
            repository = request.args.get('repo')
            matched, matched_route = self._check_route_match(path, repository=repository)
            
            if matched:
                logger.info(f"✓ MATCH: {path} -> {matched_route}")
                return jsonify({
                    'status': 'success',
                    'path': path,
                    'matched_route': matched_route
                }), 200
            else:
                logger.debug(f"✗ NO MATCH: {path}")
                return jsonify({
                    'status': 'not_found',
                    'path': path
                }), 404
    
    def run(self, host='0.0.0.0', port=8080, debug=False):
        """Run the Flask emulator."""
        logger.info(f"Starting Spring Boot Emulator on {host}:{port}")
        logger.info(f"Serving {len(self.routes)} repositories with {sum(len(r) for r in self.routes.values())} total routes")
        
        self.flask_app.run(host=host, port=port, debug=debug, threaded=True)


def main():
    parser = argparse.ArgumentParser(description='Spring Boot Emulator for Live HTTP Testing')
    parser.add_argument(
        '--spring-data-dir',
        type=str,
        required=True,
        help='Directory containing Spring route JSON files'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=8080,
        help='Port to run the emulator on (default: 8080)'
    )
    parser.add_argument(
        '--host',
        type=str,
        default='0.0.0.0',
        help='Host to bind to (default: 0.0.0.0)'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode'
    )
    
    args = parser.parse_args()
    
    # Create emulator
    emulator = SpringBootEmulator(args.spring_data_dir)
    
    # Run emulator
    emulator.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == '__main__':
    main()

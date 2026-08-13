#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data Loader Module

This module handles:
1. Loading Spring framework websites from JSON files
2. Data validation and preprocessing
3. Route extraction and normalization
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

class SpringDataLoader:
    """Loads and manages Spring framework website data"""
    
    def __init__(self, spring_data_dir: Path):
        self.spring_data_dir = spring_data_dir
        self.logger = logging.getLogger(__name__)
        self.websites = self._load_spring_websites()
        self.logger.info(f"Loaded {len(self.websites)} Spring websites")
    
    def _load_spring_websites(self) -> List[Dict]:
        """Load Spring framework websites from JSON files"""
        websites = []
        
        for json_file in self.spring_data_dir.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                routes = []
                for route_file in data.get("routeFiles", []):
                    file_path = route_file.get("filePath", "")
                    for route_data in route_file.get("routes", []):
                        routes.append({
                            'method': route_data.get("method", ""),
                            'path': route_data.get("path", ""),
                            'file_path': file_path
                        })
                
                if routes:  # Only include websites with routes
                    websites.append({
                        'repository': data.get("repository", ""),
                        'routes': routes
                    })
                    
            except Exception as e:
                self.logger.error(f"Error loading {json_file}: {e}")
                continue
        
        return websites
    
    def get_websites(self) -> List[Dict]:
        """Get list of all websites"""
        return self.websites.copy()
    
    def get_website_count(self) -> int:
        """Get total number of websites"""
        return len(self.websites)
    
    def get_total_routes(self) -> int:
        """Get total number of routes across all websites"""
        return sum(len(website['routes']) for website in self.websites)
    
    def get_website_by_name(self, repository_name: str) -> Optional[Dict]:
        """Get a specific website by repository name"""
        for website in self.websites:
            if website['repository'] == repository_name:
                return website
        return None
    
    def get_websites_with_route_count(self, min_routes: int = 0) -> List[Dict]:
        """Get websites with at least the specified number of routes"""
        return [website for website in self.websites if len(website['routes']) >= min_routes]
    
    def get_route_statistics(self) -> Dict[str, Any]:
        """Get statistics about routes across all websites"""
        total_routes = self.get_total_routes()
        route_counts = [len(website['routes']) for website in self.websites]
        
        if not route_counts:
            return {
                'total_websites': 0,
                'total_routes': 0,
                'avg_routes_per_website': 0,
                'min_routes': 0,
                'max_routes': 0
            }
        
        return {
            'total_websites': len(self.websites),
            'total_routes': total_routes,
            'avg_routes_per_website': sum(route_counts) / len(route_counts),
            'min_routes': min(route_counts),
            'max_routes': max(route_counts)
        }
    
    def log_website_details(self):
        """Log detailed information about all websites"""
        stats = self.get_route_statistics()
        
        self.logger.info(f"📊 Total websites found: {stats['total_websites']}")
        self.logger.info(f"📊 Total routes across all websites: {stats['total_routes']}")
        self.logger.info(f"📊 Average routes per website: {stats['avg_routes_per_website']:.1f}")
        self.logger.info(f"📊 Route range: {stats['min_routes']} - {stats['max_routes']}")
        
        self.logger.info("🌐 Website details:")
        for i, website in enumerate(self.websites):
            route_count = len(website['routes'])
            self.logger.info(f"   {i+1:3d}. {website['repository']}: {route_count} routes")
    
    def validate_data(self) -> bool:
        """Validate the loaded data for consistency"""
        if not self.websites:
            self.logger.error("No websites loaded")
            return False
        
        validation_errors = []
        validation_warnings = []
        
        for website in self.websites:
            if not website.get('repository'):
                validation_errors.append(f"Website missing repository name: {website}")
                continue
            
            if not website.get('routes'):
                validation_warnings.append(f"Website {website['repository']} has no routes")
                continue
            
            for route in website['routes']:
                if not route.get('method'):
                    validation_warnings.append(f"Route missing method in {website['repository']}: {route}")
                    continue
                
                if not route.get('path'):
                    validation_warnings.append(f"Route missing path in {website['repository']}: {route}")
                    continue
        
        # Log warnings but don't fail validation
        if validation_warnings:
            self.logger.warning(f"Found {len(validation_warnings)} validation warnings:")
            for warning in validation_warnings[:5]:  # Show first 5 warnings
                self.logger.warning(f"  {warning}")
            if len(validation_warnings) > 5:
                self.logger.warning(f"  ... and {len(validation_warnings) - 5} more warnings")
        
        if validation_errors:
            self.logger.error(f"Found {len(validation_errors)} validation errors:")
            for error in validation_errors:
                self.logger.error(f"  {error}")
            return False
        
        self.logger.info("✅ Data validation passed")
        return True 
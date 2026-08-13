#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data Structures Module

This module contains:
1. Data classes for validation tasks and results
2. Progress tracking classes
3. URL processing utilities
"""

import time
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from datetime import datetime

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

@dataclass
class ValidationTask:
    """Represents a validation task"""
    website: Dict
    route: Dict
    model_info: Dict
    prompt: str
    num_generations: int
    gpu_id: int

@dataclass
class ValidationResult:
    """Represents a validation result"""
    website: str
    route_method: str
    route_path: str
    route_file: str
    model_name: str
    model_type: str
    base_model: str
    prompt: str
    generated_urls: List[str]
    generated_methods: List[str]  # HTTP methods for each generated URL
    generation_time: float
    urls_per_second: float
    gpu_id: int
    timestamp: str

@dataclass
class CoverageResult:
    """Represents a coverage validation result"""
    run_number: int
    website: str
    model_name: str
    matched_urls: List[str]
    partial_matched_urls: List[str]
    false_urls: List[str]
    all_generated: List[str]
    steps: List[Dict]
    coverage: float
    num_routes: int
    loops: int
    reached_full_coverage: bool
    end_time: str
    total_generated: int
    total_raw_responses: int
    exact_match_ratio: float
    partial_match_ratio: float
    false_url_ratio: float
    input_effectiveness: Dict

class ProgressTracker:
    """Track progress for different levels of validation"""
    
    def __init__(self, total_tasks: int, total_websites: int, total_models: int):
        self.total_tasks = total_tasks
        self.total_websites = total_websites
        self.total_models = total_models
        self.completed_tasks = 0
        self.completed_websites = set()
        self.completed_models = set()
        self.start_time = time.time()
        
        # Progress bars
        self.main_progress = None
        self.website_progress = None
        self.model_progress = None
        self.task_progress = None
        
        if TQDM_AVAILABLE:
            self._init_progress_bars()
    
    def _init_progress_bars(self):
        """Initialize progress bars"""
        self.main_progress = tqdm(
            total=self.total_tasks,
            desc="🎯 Overall Progress",
            unit="tasks",
            position=0,
            leave=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        )
        
        self.website_progress = tqdm(
            total=self.total_websites,
            desc="🌐 Websites",
            unit="website",
            position=1,
            leave=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
        )
        
        self.model_progress = tqdm(
            total=self.total_models,
            desc="🤖 Models",
            unit="model",
            position=2,
            leave=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
        )
        
        self.task_progress = tqdm(
            total=0,
            desc="⚡ Current Task",
            unit="gen",
            position=3,
            leave=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        )
    
    def update_task_progress(self, current_generations: int, total_generations: int, model_name: str, website: str):
        """Update current task progress"""
        if TQDM_AVAILABLE and self.task_progress:
            self.task_progress.total = total_generations
            self.task_progress.n = current_generations
            self.task_progress.set_description(f"⚡ {model_name[:15]} on {website[:20]}")
            self.task_progress.refresh()
    
    def complete_task(self, result: ValidationResult):
        """Mark a task as completed"""
        self.completed_tasks += 1
        self.completed_websites.add(result.website)
        self.completed_models.add(result.model_name)
        
        if TQDM_AVAILABLE:
            if self.main_progress:
                self.main_progress.update(1)
                self.main_progress.set_postfix({
                    'Completed': f"{self.completed_tasks}/{self.total_tasks}",
                    'Rate': f"{result.urls_per_second:.1f} URLs/s"
                })
            
            if self.website_progress:
                self.website_progress.n = len(self.completed_websites)
                self.website_progress.refresh()
            
            if self.model_progress:
                self.model_progress.n = len(self.completed_models)
                self.model_progress.refresh()
    
    def close(self):
        """Close all progress bars"""
        if TQDM_AVAILABLE:
            if self.main_progress:
                self.main_progress.close()
            if self.website_progress:
                self.website_progress.close()
            if self.model_progress:
                self.model_progress.close()
            if self.task_progress:
                self.task_progress.close()

def _extract_urls_and_methods_from_response(response_text: str) -> tuple:
    """Extract individual URLs and their HTTP methods from a response that may contain multiple URLs."""
    if not response_text:
        return [], []
    
    # Split by common delimiters that might separate multiple URLs
    # Look for patterns like "GET /url1 GET /url2" or "/url1 /url2" or "url1 url2"
    urls = []
    methods = []
    
    # Remove HTTP methods and extract just the URL paths
    import re
    
    # Pattern to match HTTP method + URL path (including file extensions)
    method_url_pattern = r'(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+(/(?:[a-zA-Z0-9\-_<>:{}]+/?)*(?:\.[a-zA-Z0-9]+)?)'
    
    # Find all method + URL patterns in the response
    method_url_matches = re.findall(method_url_pattern, response_text, re.IGNORECASE)
    
    for method, url in method_url_matches:
        # Clean up the URL
        url = url.strip()
        if url and len(url) > 1:  # Must be more than just "/"
            urls.append(url)
            methods.append(method.upper())
    
    # If no method+URL patterns found, try just URL patterns
    if not urls:
        # Pattern to match URL paths (starting with / and containing alphanumeric, -, _, <, >, :, etc., including file extensions)
        url_pattern = r'/(?:[a-zA-Z0-9\-_<>:{}]+/?)*(?:\.[a-zA-Z0-9]+)?'
        
        # Find all URL patterns in the response
        found_urls = re.findall(url_pattern, response_text)
        
        for url in found_urls:
            # Clean up the URL
            url = url.strip()
            if url and len(url) > 1:  # Must be more than just "/"
                urls.append(url)
                methods.append("UNKNOWN")  # No method found
    
    # If still no URLs found, try splitting by spaces and filtering
    if not urls:
        parts = response_text.split()
        for part in parts:
            part = part.strip()
            if part.startswith('/') and len(part) > 1:
                urls.append(part)
                methods.append("UNKNOWN")  # No method found
    
    # Remove duplicates while preserving order and method pairing
    seen = set()
    unique_urls = []
    unique_methods = []
    for i, url in enumerate(urls):
        if url not in seen:
            seen.add(url)
            unique_urls.append(url)
            # Ensure method is properly paired with URL
            if i < len(methods):
                unique_methods.append(methods[i])
            else:
                unique_methods.append("UNKNOWN")
    
    # Verify that URLs and methods have the same length
    if len(unique_urls) != len(unique_methods):
        # Pad methods if needed
        while len(unique_methods) < len(unique_urls):
            unique_methods.append("UNKNOWN")
        # Truncate methods if too many
        unique_methods = unique_methods[:len(unique_urls)]
    
    return unique_urls, unique_methods

def _extract_urls_from_response(response_text: str) -> List[str]:
    """Extract individual URLs from a response that may contain multiple URLs or HTTP methods."""
    urls, _ = _extract_urls_and_methods_from_response(response_text)
    return urls

def _normalize_url(url: str) -> str:
    """Normalize a URL for comparison: remove leading/trailing slashes, lowercase, etc."""
    url = url.strip().lower()
    if url.startswith("/"):
        url = url[1:]
    if url.endswith("/"):
        url = url[:-1]
    return url

def _split_url_parts(url: str) -> List[str]:
    """Split a URL into parts, treating variables as placeholders."""
    url = _normalize_url(url)
    return [p if not (p.startswith("<") and p.endswith(">")) and not (p.startswith("{") and p.endswith("}")) else "<VAR>" for p in url.split("/")]

def _is_variable_part(part: str) -> bool:
    """Check if a URL part is a variable placeholder."""
    return (part.startswith("<") and part.endswith(">")) or (part.startswith("{") and part.endswith("}"))

def _url_exact_match(gen_url: str, ref_url: str) -> bool:
    """Check if two URLs match exactly, ignoring variable names but matching structure and variable positions."""
    gen_parts = _split_url_parts(gen_url)
    ref_parts = _split_url_parts(ref_url)
    if len(gen_parts) != len(ref_parts):
        return False
    for g, r in zip(gen_parts, ref_parts):
        if g == r:
            continue
        if _is_variable_part(g) and _is_variable_part(r):
            continue
        return False
    return True

def _url_partial_match(gen_url: str, ref_url: str) -> bool:
    """Check if any part of the generated URL matches the reference URL (substring or partial path)."""
    gen_url_norm = _normalize_url(gen_url)
    ref_url_norm = _normalize_url(ref_url)
    return gen_url_norm in ref_url_norm or ref_url_norm in gen_url_norm or bool(set(gen_url_norm.split("/")) & set(ref_url_norm.split("/"))) 
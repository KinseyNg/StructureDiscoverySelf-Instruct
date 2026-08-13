#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full Distributed Validation - Uses ALL Models
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from distributed_spring_validation import DistributedSpringValidator
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_full_validation():
    """Run validation with ALL models"""
    
    logger.info("🚀 Starting FULL Distributed Validation with ALL Models...")
    
    # Initialize validator
    validator = DistributedSpringValidator()
    
    # Run with latest models from each type and comprehensive testing
    results = validator.run_distributed_validation(
        num_websites=20,             # Test 20 websites
        num_routes_per_website=2,    # 2 routes per website
        num_generations=100,         # 100 generations per route
        max_models=None,             # Use latest models from each type
        max_workers=None             # Auto-detect based on GPUs
    )
    
    logger.info(f"✅ Full validation completed with {len(results)} results")
    
    # Print comprehensive summary
    if results:
        total_urls = sum(len(r.generated_urls) for r in results)
        total_time = sum(r.generation_time for r in results)
        avg_speed = sum(r.urls_per_second for r in results) / len(results)
        unique_models = len(set(r.model_name for r in results))
        unique_gpus = len(set(r.gpu_id for r in results))
        
        logger.info(f"📊 FULL Validation Summary:")
        logger.info(f"  Total URLs generated: {total_urls}")
        logger.info(f"  Total time: {total_time:.2f}s")
        logger.info(f"  Average speed: {avg_speed:.1f} URLs/s")
        logger.info(f"  Models used: {unique_models}")
        logger.info(f"  GPUs used: {unique_gpus}")
        logger.info(f"  Results: {len(results)}")
    
    return len(results) > 0

if __name__ == "__main__":
    success = run_full_validation()
    if success:
        print("✅ Full distributed validation completed successfully!")
        sys.exit(0)
    else:
        print("❌ Full distributed validation failed!")
        sys.exit(1) 
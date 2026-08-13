#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main Entry Point for Distributed Spring Validation

This is the main script that uses the modular validation system.
It provides a clean interface to run both distributed and coverage validation.
"""

import sys
from pathlib import Path
from datetime import datetime

# Add the validation_modules package to the path
sys.path.insert(0, str(Path(__file__).parent / "validation_modules"))

from validation_modules.validator import DistributedSpringValidator

def main():
    """Main function to run the validation process"""
    
    print("🚀 Starting Distributed Spring Validation (Modular Version)")
    print("=" * 80)
    
    try:
        # Initialize the validator
        validator = DistributedSpringValidator()
        
        # Calculate total websites and routes
        total_websites = validator.data_loader.get_website_count()
        total_routes = validator.data_loader.get_total_routes()
        
        validator.logger.info(f"📊 Total websites found: {total_websites}")
        validator.logger.info(f"📊 Total routes across all websites: {total_routes}")
        
        # Log website details
        validator.data_loader.log_website_details()
        
        # Run distributed validation for ALL websites
        validator.logger.info("🚀 Starting distributed validation for ALL websites...")
        results = validator.run_distributed_validation(
            num_websites=total_websites,  # Process ALL websites
            num_routes_per_website=1,     # 1 route per website (can be adjusted)
            num_generations=50,           # Base generations per route (used if dynamic_generations=False)
            max_models=0,                 # Use ALL models (0 means no limit)
            max_workers=0,                # Auto-detect based on GPUs (0 means auto-detect)
            dynamic_generations=True      # Use dynamic generations based on website route count
        )
        
        validator.logger.info(f"✅ Distributed validation completed with {len(results)} test cases")
        
        # Note: Coverage validation is not implemented in the modular version yet
        # You can use the original script for coverage validation
        validator.logger.info("📝 Note: Coverage validation not implemented in modular version")
        validator.logger.info("   Use the original distributed_spring_validation.py for coverage validation")
        
        # Calculate final statistics with dynamic generations
        total_dynamic_generations = sum(len(website['routes']) * 10 for website in validator.data_loader.get_websites())  # Route count × 10 per website
        
        validator.logger.info(f"📈 Final Statistics:")
        validator.logger.info(f"   🌐 Websites processed: {total_websites}")
        validator.logger.info(f"   📊 Total routes: {total_routes}")
        validator.logger.info(f"   🤖 Models used: {validator.model_manager.get_model_count()}")
        validator.logger.info(f"   🎯 Distributed generations (dynamic): {total_dynamic_generations:,}")
        
        # Final summary of all log locations
        final_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # 24-hour format
        print("=" * 80)
        print("📁 FINAL LOG FILE SUMMARY")
        print("=" * 80)
        print(f"📂 Main Output Directory: {validator.config.output_dir}")
        print(f"📄 Main Log File: {validator.config.output_dir}/distributed_spring_validation.log")
        print(f"📊 Results Directory: {validator.config.results_dir}")
        print(f"📁 Website-Model Subfolders: {validator.config.results_dir}/*/")
        print(f"🔍 To monitor main logs: tail -f validation_output_*/distributed_spring_validation.log")
        print(f"📈 To check results: ls -la validation_output_*/")
        print(f"📁 To check website-model folders: ls -la validation_output_*/*/")
        print(f"🎯 To check progress: ls -la validation_output_*/progress/")
        print(f"💾 Each run saves complete JSON data immediately to website-model subfolders")
        print("=" * 80)
        
        print("\n🎉 Validation completed successfully!")
        print("📊 Check the output directory for detailed results and logs.")
        
    except Exception as e:
        print(f"❌ Error during validation: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 
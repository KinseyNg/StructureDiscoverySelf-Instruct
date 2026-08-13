#!/usr/bin/env python3
"""
Spring Framework URL Validation Program

This program validates trained language models by:
1. Loading Spring framework route data from JSON files
2. Randomly selecting URLs from each website
3. Testing each URL against all trained models (normal and seeddialogs)
4. Recording the generated responses for analysis
"""

import json
import os
import random
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
from datetime import datetime
import argparse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('spring_validation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class Route:
    """Represents a Spring route"""
    method: str
    path: str
    file_path: str

@dataclass
class Website:
    """Represents a Spring website with its routes"""
    repository: str
    framework: str
    routes: List[Route]

@dataclass
class ModelConfig:
    """Configuration for a trained model"""
    name: str
    path: str
    type: str  # 'normal' or 'seeddialog'
    base_model: str

class SpringValidationProgram:
    def __init__(self, output_dir: str = "output", spring_data_dir: str = "SpringVaildationSet/spring"):
        self.output_dir = Path(output_dir)
        self.spring_data_dir = Path(spring_data_dir)
        self.results_dir = Path("validation_results")
        self.results_dir.mkdir(exist_ok=True)
        
        # Load all models
        self.models = self._load_all_models()
        logger.info(f"Loaded {len(self.models)} models")
        
        # Load Spring websites
        self.websites = self._load_spring_websites()
        logger.info(f"Loaded {len(self.websites)} Spring websites")
        
    def _load_all_models(self) -> List[ModelConfig]:
        """Load all trained models from the output directory"""
        models = []
        
        # Find all model directories
        for model_dir in self.output_dir.iterdir():
            if not model_dir.is_dir():
                continue
                
            model_name = model_dir.name
            
            # Determine model type and base model
            if "seeddialog" in model_name:
                model_type = "seeddialog"
                # Extract base model name
                parts = model_name.split("_")
                if len(parts) >= 2:
                    base_model = parts[1]
                else:
                    base_model = "unknown"
            else:
                model_type = "normal"
                # Extract base model name
                parts = model_name.split("_")
                if len(parts) >= 1:
                    base_model = parts[0]
                else:
                    base_model = "unknown"
            
            # Check if model files exist
            if (model_dir / "pytorch_model.bin").exists() or (model_dir / "adapter_model.bin").exists():
                models.append(ModelConfig(
                    name=model_name,
                    path=str(model_dir),
                    type=model_type,
                    base_model=base_model
                ))
                logger.info(f"Found model: {model_name} ({model_type}) - {base_model}")
        
        return models
    
    def _load_spring_websites(self) -> List[Website]:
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
                        routes.append(Route(
                            method=route_data.get("method", ""),
                            path=route_data.get("path", ""),
                            file_path=file_path
                        ))
                
                websites.append(Website(
                    repository=data.get("repository", ""),
                    framework=data.get("framework", ""),
                    routes=routes
                ))
                
            except Exception as e:
                logger.error(f"Error loading {json_file}: {e}")
                continue
        
        return websites
    
    def _generate_prompt(self, route: Route) -> str:
        """Generate a prompt for the model based on the route"""
        prompt = f"""Given this Spring Boot route:
Method: {route.method}
Path: {route.path}
File: {route.file_path}

Generate a complete URL that would match this route pattern. Include the base URL and any necessary parameters.

URL:"""
        return prompt
    
    def _load_model_and_tokenizer(self, model_config: ModelConfig):
        """Load a specific model and tokenizer"""
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_config.path)
            model = AutoModelForCausalLM.from_pretrained(
                model_config.path,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
            return model, tokenizer
        except Exception as e:
            logger.error(f"Error loading model {model_config.name}: {e}")
            return None, None
    
    def _generate_response(self, model, tokenizer, prompt: str, max_length: int = 512) -> str:
        """Generate a response from the model"""
        try:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=100,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract only the generated part (after the prompt)
            generated_text = response[len(prompt):].strip()
            return generated_text
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return ""
    
    def validate_models(self, num_tests_per_website: int = 1, num_generations_per_test: int = 100):
        """Main validation function"""
        logger.info(f"Starting validation with {num_tests_per_website} tests per website and {num_generations_per_test} generations per test")
        
        results = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Randomly select websites for testing
        selected_websites = random.sample(self.websites, min(50, len(self.websites)))
        
        for website_idx, website in enumerate(selected_websites):
            logger.info(f"Processing website {website_idx + 1}/{len(selected_websites)}: {website.repository}")
            
            if not website.routes:
                logger.warning(f"No routes found for {website.repository}")
                continue
            
            # Randomly select routes for testing
            selected_routes = random.sample(website.routes, min(num_tests_per_website, len(website.routes)))
            
            for route_idx, route in enumerate(selected_routes):
                logger.info(f"  Testing route {route_idx + 1}/{len(selected_routes)}: {route.method} {route.path}")
                
                prompt = self._generate_prompt(route)
                
                # Test each model
                for model_config in self.models:
                    logger.info(f"    Testing model: {model_config.name}")
                    
                    # Load model
                    model, tokenizer = self._load_model_and_tokenizer(model_config)
                    if model is None or tokenizer is None:
                        continue
                    
                    # Generate responses
                    generated_urls = []
                    for gen_idx in range(num_generations_per_test):
                        if gen_idx % 20 == 0:
                            logger.info(f"      Generation {gen_idx + 1}/{num_generations_per_test}")
                        
                        generated_url = self._generate_response(model, tokenizer, prompt)
                        generated_urls.append(generated_url)
                        
                        # Small delay to prevent overwhelming the system
                        time.sleep(0.1)
                    
                    # Record results
                    result = {
                        'timestamp': timestamp,
                        'website': website.repository,
                        'route_method': route.method,
                        'route_path': route.path,
                        'route_file': route.file_path,
                        'model_name': model_config.name,
                        'model_type': model_config.type,
                        'base_model': model_config.base_model,
                        'prompt': prompt,
                        'generated_urls': generated_urls,
                        'num_generations': len(generated_urls)
                    }
                    results.append(result)
                    
                    # Clear GPU memory
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        
        # Save results
        self._save_results(results, timestamp)
        logger.info(f"Validation completed. Results saved to validation_results/")
        
        return results
    
    def _save_results(self, results: List[Dict], timestamp: str):
        """Save validation results to files"""
        
        # Save detailed results as JSON
        detailed_file = self.results_dir / f"spring_validation_detailed_{timestamp}.json"
        with open(detailed_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Create summary DataFrame
        summary_data = []
        for result in results:
            summary_data.append({
                'website': result['website'],
                'route_method': result['route_method'],
                'route_path': result['route_path'],
                'model_name': result['model_name'],
                'model_type': result['model_type'],
                'base_model': result['base_model'],
                'num_generations': result['num_generations'],
                'avg_url_length': sum(len(url) for url in result['generated_urls']) / len(result['generated_urls']) if result['generated_urls'] else 0,
                'unique_urls': len(set(result['generated_urls'])),
                'empty_responses': sum(1 for url in result['generated_urls'] if not url.strip())
            })
        
        df = pd.DataFrame(summary_data)
        
        # Save summary as CSV
        summary_file = self.results_dir / f"spring_validation_summary_{timestamp}.csv"
        df.to_csv(summary_file, index=False)
        
        # Save generated URLs separately for analysis
        urls_data = []
        for result in results:
            for i, url in enumerate(result['generated_urls']):
                urls_data.append({
                    'website': result['website'],
                    'route_method': result['route_method'],
                    'route_path': result['route_path'],
                    'model_name': result['model_name'],
                    'model_type': result['model_type'],
                    'base_model': result['base_model'],
                    'generation_index': i,
                    'generated_url': url
                })
        
        urls_df = pd.DataFrame(urls_data)
        urls_file = self.results_dir / f"spring_validation_urls_{timestamp}.csv"
        urls_df.to_csv(urls_file, index=False)
        
        logger.info(f"Results saved:")
        logger.info(f"  Detailed: {detailed_file}")
        logger.info(f"  Summary: {summary_file}")
        logger.info(f"  URLs: {urls_file}")
    
    def generate_report(self, results: List[Dict]):
        """Generate a comprehensive validation report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = self.results_dir / f"spring_validation_report_{timestamp}.txt"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("Spring Framework URL Validation Report\n")
            f.write("=" * 50 + "\n\n")
            
            # Overall statistics
            f.write(f"Total websites tested: {len(set(r['website'] for r in results))}\n")
            f.write(f"Total models tested: {len(set(r['model_name'] for r in results))}\n")
            f.write(f"Total test cases: {len(results)}\n")
            f.write(f"Total generated URLs: {sum(len(r['generated_urls']) for r in results)}\n\n")
            
            # Model performance summary
            f.write("Model Performance Summary:\n")
            f.write("-" * 30 + "\n")
            
            model_stats = {}
            for result in results:
                model_name = result['model_name']
                if model_name not in model_stats:
                    model_stats[model_name] = {
                        'total_generations': 0,
                        'empty_responses': 0,
                        'unique_urls': set(),
                        'url_lengths': []
                    }
                
                model_stats[model_name]['total_generations'] += len(result['generated_urls'])
                model_stats[model_name]['empty_responses'] += sum(1 for url in result['generated_urls'] if not url.strip())
                model_stats[model_name]['unique_urls'].update(result['generated_urls'])
                model_stats[model_name]['url_lengths'].extend([len(url) for url in result['generated_urls']])
            
            for model_name, stats in model_stats.items():
                avg_length = sum(stats['url_lengths']) / len(stats['url_lengths']) if stats['url_lengths'] else 0
                f.write(f"\n{model_name}:\n")
                f.write(f"  Total generations: {stats['total_generations']}\n")
                f.write(f"  Empty responses: {stats['empty_responses']} ({stats['empty_responses']/stats['total_generations']*100:.1f}%)\n")
                f.write(f"  Unique URLs: {len(stats['unique_urls'])}\n")
                f.write(f"  Average URL length: {avg_length:.1f} characters\n")
            
            f.write(f"\nReport generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        logger.info(f"Report generated: {report_file}")

def main():
    parser = argparse.ArgumentParser(description="Spring Framework URL Validation Program")
    parser.add_argument("--websites", type=int, default=50, help="Number of websites to test (default: 50)")
    parser.add_argument("--tests-per-website", type=int, default=1, help="Number of routes to test per website (default: 1)")
    parser.add_argument("--generations-per-test", type=int, default=100, help="Number of generations per test (default: 100)")
    parser.add_argument("--output-dir", type=str, default="output", help="Directory containing trained models")
    parser.add_argument("--spring-data-dir", type=str, default="SpringVaildationSet/spring", help="Directory containing Spring route data")
    
    args = parser.parse_args()
    
    # Initialize validation program
    validator = SpringValidationProgram(
        output_dir=args.output_dir,
        spring_data_dir=args.spring_data_dir
    )
    
    # Run validation
    results = validator.validate_models(
        num_tests_per_website=args.tests_per_website,
        num_generations_per_test=args.generations_per_test
    )
    
    # Generate report
    validator.generate_report(results)
    
    logger.info("Validation program completed successfully!")

if __name__ == "__main__":
    main() 
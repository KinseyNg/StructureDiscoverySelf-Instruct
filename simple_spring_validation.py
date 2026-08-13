#!/usr/bin/env python3
"""
Simplified Spring Framework URL Validation Program

This program validates trained language models by testing them with Spring framework URLs.
"""

import json
import os
import random
import time
import logging
from pathlib import Path
from typing import List, Dict, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
from datetime import datetime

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

class SimpleSpringValidator:
    def __init__(self, output_dir: str = "output", spring_data_dir: str = "SpringVaildationSet/spring"):
        self.output_dir = Path(output_dir)
        self.spring_data_dir = Path(spring_data_dir)
        self.results_dir = Path("validation_results")
        self.results_dir.mkdir(exist_ok=True)
        
        # GPU optimization settings
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        if torch.cuda.is_available():
            logger.info(f"GPU: {torch.cuda.get_device_name()}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        # Load all models
        self.models = self._load_all_models()
        logger.info(f"Loaded {len(self.models)} models")
        
        # Load Spring websites
        self.websites = self._load_spring_websites()
        logger.info(f"Loaded {len(self.websites)} Spring websites")
    
    def _load_all_models(self) -> List[Dict]:
        """Load all available trained models"""
        models = []
        
        for model_dir in self.output_dir.iterdir():
            if not model_dir.is_dir():
                continue
            
            model_name = model_dir.name
            
            # Skip if no model files
            if not ((model_dir / "pytorch_model.bin").exists() or 
                   (model_dir / "adapter_model.bin").exists() or
                   (model_dir / "model.safetensors").exists() or
                   (model_dir / "adapter_model.safetensors").exists()):
                continue
            
            # Determine model type
            model_type = "seeddialog" if "seeddialog" in model_name else "normal"
            
            # Extract base model name
            parts = model_name.split("_")
            base_model = parts[1] if len(parts) > 1 and model_type == "seeddialog" else parts[0]
            
            models.append({
                'name': model_name,
                'path': str(model_dir),
                'type': model_type,
                'base_model': base_model
            })
            
            logger.info(f"Found model: {model_name} ({model_type})")
        
        return models
    
    def _load_spring_websites(self) -> List[Dict]:
        """Load Spring websites from JSON files"""
        websites = []
        
        json_files = list(self.spring_data_dir.glob("*.json"))
        logger.info(f"Found {len(json_files)} Spring website files")
        
        for json_file in json_files[:100]:  # Limit to first 100 for testing
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                routes = []
                for route_file in data.get("routeFiles", []):
                    for route_data in route_file.get("routes", []):
                        routes.append({
                            'method': route_data.get("method", ""),
                            'path': route_data.get("path", ""),
                            'file_path': route_file.get("filePath", "")
                        })
                
                if routes:  # Only include websites with routes
                    websites.append({
                        'repository': data.get("repository", ""),
                        'routes': routes
                    })
                    
            except Exception as e:
                logger.error(f"Error loading {json_file}: {e}")
                continue
        
        return websites
    
    def _generate_prompt(self, route: Dict) -> str:
        """Generate a prompt for URL generation"""
        return f"""Input:
{route['method']} {route['path']}

Output:"""
    
    def _load_model(self, model_info: Dict):
        """Load a specific model"""
        try:
            logger.info(f"Loading model: {model_info['name']}")
            tokenizer = AutoTokenizer.from_pretrained(model_info['path'])
            model = AutoModelForCausalLM.from_pretrained(
                model_info['path'],
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
            return model, tokenizer
        except Exception as e:
            logger.error(f"Error loading model {model_info['name']}: {e}")
            return None, None
    
    def _generate_url(self, model, tokenizer, prompt: str) -> str:
        """Generate a URL from the model"""
        try:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            
            # Move inputs to the same device as the model
            if torch.cuda.is_available():
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=100,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            generated_text = response[len(prompt):].strip()
            return generated_text
            
        except Exception as e:
            logger.error(f"Error generating URL: {e}")
            return ""
    
    def run_validation(self, num_websites: int = 20, num_routes_per_website: int = 1, num_generations: int = 100):
        """Run the validation process"""
        logger.info(f"Starting validation: {num_websites} websites, {num_routes_per_website} routes per website, {num_generations} generations per route")
        
        # Select random websites
        selected_websites = random.sample(self.websites, min(num_websites, len(self.websites)))
        
        results = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        for website_idx, website in enumerate(selected_websites):
            logger.info(f"Website {website_idx + 1}/{len(selected_websites)}: {website['repository']}")
            
            # Select random routes
            selected_routes = random.sample(website['routes'], min(num_routes_per_website, len(website['routes'])))
            
            for route_idx, route in enumerate(selected_routes):
                logger.info(f"  Route {route_idx + 1}: {route['method']} {route['path']}")
                
                prompt = self._generate_prompt(route)
                
                # Test each model
                for model_idx, model_info in enumerate(self.models):
                    logger.info(f"    Model {model_idx + 1}/{len(self.models)}: {model_info['name']}")
                    
                    # Load model
                    model, tokenizer = self._load_model(model_info)
                    if model is None or tokenizer is None:
                        continue
                    
                    # Generate URLs
                    generated_urls = []
                    for gen_idx in range(num_generations):
                        if gen_idx % 20 == 0:
                            logger.info(f"      Generation {gen_idx + 1}/{num_generations}")
                        
                        url = self._generate_url(model, tokenizer, prompt)
                        generated_urls.append(url)
                        
                        time.sleep(0.1)  # Small delay
                    
                    # Record results
                    result = {
                        'website': website['repository'],
                        'route_method': route['method'],
                        'route_path': route['path'],
                        'route_file': route['file_path'],
                        'model_name': model_info['name'],
                        'model_type': model_info['type'],
                        'base_model': model_info['base_model'],
                        'prompt': prompt,
                        'generated_urls': generated_urls,
                        'timestamp': timestamp
                    }
                    results.append(result)
                    
                    # Clear GPU memory
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        
        # Save results
        self._save_results(results, timestamp)
        logger.info("Validation completed!")
        
        return results
    
    def _save_results(self, results: List[Dict], timestamp: str):
        """Save validation results"""
        
        # Save detailed results
        detailed_file = self.results_dir / f"spring_validation_{timestamp}.json"
        with open(detailed_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Create summary
        summary_data = []
        for result in results:
            summary_data.append({
                'website': result['website'],
                'route_method': result['route_method'],
                'route_path': result['route_path'],
                'model_name': result['model_name'],
                'model_type': result['model_type'],
                'base_model': result['base_model'],
                'num_generations': len(result['generated_urls']),
                'unique_urls': len(set(result['generated_urls'])),
                'empty_responses': sum(1 for url in result['generated_urls'] if not url.strip()),
                'avg_url_length': sum(len(url) for url in result['generated_urls']) / len(result['generated_urls']) if result['generated_urls'] else 0
            })
        
        df = pd.DataFrame(summary_data)
        summary_file = self.results_dir / f"spring_validation_summary_{timestamp}.csv"
        df.to_csv(summary_file, index=False)
        
        # Save all generated URLs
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

def main():
    # Initialize validator
    validator = SimpleSpringValidator()
    
    # Run validation with smaller numbers for testing
    results = validator.run_validation(
        num_websites=10,  # Test 10 websites
        num_routes_per_website=1,  # 1 route per website
        num_generations=50  # 50 generations per route
    )
    
    logger.info(f"Validation completed with {len(results)} test cases")

if __name__ == "__main__":
    main() 
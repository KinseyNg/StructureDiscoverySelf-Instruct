#!/usr/bin/env python3
"""
Fixed Spring Framework URL Validation Program

This version fixes the corda_config loading issue with your trained models.
"""

import json
import os
import random
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
from datetime import datetime
import gc

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('fixed_spring_validation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class FixedSpringValidator:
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
        
        # Pre-loaded models cache
        self.model_cache = {}
        
    def _load_all_models(self) -> List[Dict]:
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
                parts = model_name.split("_")
                base_model = parts[1] if len(parts) >= 2 else "unknown"
            else:
                model_type = "normal"
                parts = model_name.split("_")
                base_model = parts[0] if len(parts) >= 1 else "unknown"
            
            # Check if model files exist
            if ((model_dir / "pytorch_model.bin").exists() or 
                (model_dir / "adapter_model.bin").exists() or
                (model_dir / "adapter_model.safetensors").exists() or
                (model_dir / "model.safetensors").exists()):
                models.append({
                    'name': model_name,
                    'path': str(model_dir),
                    'type': model_type,
                    'base_model': base_model
                })
                logger.info(f"Found model: {model_name} ({model_type})")
        
        return models
    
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
                logger.error(f"Error loading {json_file}: {e}")
                continue
        
        return websites
    
    def _load_model_fixed(self, model_info: Dict):
        """Load a model with fixes for corda_config issue"""
        try:
            logger.info(f"Loading model: {model_info['name']}")
            
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_info['path'])
            
            # Try loading with different approaches
            model = None
            
            # Approach 1: Try with ignore_mismatched_sizes
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_info['path'],
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True,
                    ignore_mismatched_sizes=True
                )
                logger.info(f"Model {model_info['name']} loaded successfully")
            except Exception as e1:
                logger.warning(f"First loading attempt failed: {e1}")
                
                # Approach 2: Try with different device mapping
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        model_info['path'],
                        torch_dtype=torch.float16,
                        device_map={"": 0},  # Force to GPU 0
                        trust_remote_code=True,
                        ignore_mismatched_sizes=True
                    )
                    logger.info(f"Model {model_info['name']} loaded successfully (approach 2)")
                except Exception as e2:
                    logger.warning(f"Second loading attempt failed: {e2}")
                    
                    # Approach 3: Try with CPU first then move to GPU
                    try:
                        model = AutoModelForCausalLM.from_pretrained(
                            model_info['path'],
                            torch_dtype=torch.float16,
                            device_map="cpu",
                            trust_remote_code=True,
                            ignore_mismatched_sizes=True
                        )
                        if torch.cuda.is_available():
                            model = model.to(self.device)
                        logger.info(f"Model {model_info['name']} loaded successfully (approach 3)")
                    except Exception as e3:
                        logger.error(f"All loading attempts failed for {model_info['name']}: {e3}")
                        return None, None
            
            if model is not None:
                # Set to evaluation mode
                model.eval()
                
                # Enable optimizations
                if hasattr(model, 'half'):
                    model = model.half()  # Ensure half precision
                
                # Compile model for faster inference (PyTorch 2.0+)
                try:
                    model = torch.compile(model, mode="reduce-overhead")
                    logger.info(f"Model {model_info['name']} compiled for faster inference")
                except Exception as e:
                    logger.warning(f"Could not compile model {model_info['name']}: {e}")
            
            return model, tokenizer
            
        except Exception as e:
            logger.error(f"Error loading model {model_info['name']}: {e}")
            return None, None
    
    def _generate_batch_urls_fixed(self, model, tokenizer, prompts: List[str], batch_size: int = 4) -> List[str]:
        """Generate URLs in batches for better GPU utilization"""
        try:
            all_generated_urls = []
            
            # Process in batches
            for i in range(0, len(prompts), batch_size):
                batch_prompts = prompts[i:i + batch_size]
                
                # Tokenize batch
                inputs = tokenizer(
                    batch_prompts, 
                    return_tensors="pt", 
                    truncation=True, 
                    max_length=256,  # Reduced for speed
                    padding=True
                )
                
                # Move to GPU
                if torch.cuda.is_available():
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Generate with optimized parameters
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=50,  # Reduced for speed
                        temperature=0.7,
                        do_sample=True,
                        pad_token_id=tokenizer.eos_token_id,
                        use_cache=True,  # Enable KV cache
                        repetition_penalty=1.1,  # Prevent repetition
                        early_stopping=True  # Stop early if possible
                    )
                
                # Decode batch
                for j, output in enumerate(outputs):
                    response = tokenizer.decode(output, skip_special_tokens=True)
                    prompt_length = len(batch_prompts[j])
                    generated_text = response[prompt_length:].strip()
                    all_generated_urls.append(generated_text)
                
                # Clear cache after each batch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            return all_generated_urls
            
        except Exception as e:
            logger.error(f"Error in batch generation: {e}")
            return [""] * len(prompts)
    
    def _generate_single_url_fixed(self, model, tokenizer, prompt: str) -> str:
        """Generate a single URL (fallback method)"""
        try:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            
            # Move inputs to the same device as the model
            if torch.cuda.is_available():
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=50,  # Reduced for speed
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                    repetition_penalty=1.1,
                    early_stopping=True
                )
            
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            generated_text = response[len(prompt):].strip()
            return generated_text
            
        except Exception as e:
            logger.error(f"Error generating URL: {e}")
            return ""
    
    def _generate_prompt(self, route: Dict) -> str:
        """Generate a prompt for URL generation"""
        return f"""Given this Spring Boot route:
Method: {route['method']}
Path: {route['path']}
File: {route['file_path']}

Generate a complete URL that would match this route pattern. Include the base URL and any necessary parameters.

URL:"""
    
    def run_validation_fixed(self, num_websites: int = 5, num_routes_per_website: int = 1, 
                           num_generations: int = 20, batch_size: int = 4, 
                           preload_models: bool = False, max_models: int = 3):
        """Run the validation process with fixes for your models"""
        logger.info(f"Starting fixed validation: {num_websites} websites, {num_routes_per_website} routes per website, {num_generations} generations per route")
        logger.info(f"Batch size: {batch_size}, Preload models: {preload_models}, Max models: {max_models}")
        
        # Limit number of models for faster testing
        if max_models and len(self.models) > max_models:
            self.models = self.models[:max_models]
            logger.info(f"Limited to {max_models} models for faster testing")
        
        # Select random websites
        selected_websites = random.sample(self.websites, min(num_websites, len(self.websites)))
        
        results = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Preload models if requested
        if preload_models:
            logger.info("Preloading models...")
            for model_info in self.models:
                model, tokenizer = self._load_model_fixed(model_info)
                if model is not None and tokenizer is not None:
                    self.model_cache[model_info['name']] = (model, tokenizer)
                    logger.info(f"Preloaded model: {model_info['name']}")
        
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
                    
                    # Get model from cache or load it
                    if model_info['name'] in self.model_cache:
                        model, tokenizer = self.model_cache[model_info['name']]
                    else:
                        model, tokenizer = self._load_model_fixed(model_info)
                        if model is None or tokenizer is None:
                            continue
                    
                    # Generate URLs with batching
                    start_time = time.time()
                    generated_urls = []
                    
                    if batch_size > 1 and num_generations > batch_size:
                        # Use batch processing
                        prompts = [prompt] * num_generations
                        generated_urls = self._generate_batch_urls_fixed(model, tokenizer, prompts, batch_size)
                    else:
                        # Use single generation
                        for gen_idx in range(num_generations):
                            if gen_idx % 10 == 0:
                                logger.info(f"      Generation {gen_idx + 1}/{num_generations}")
                            
                            url = self._generate_single_url_fixed(model, tokenizer, prompt)
                            generated_urls.append(url)
                    
                    generation_time = time.time() - start_time
                    urls_per_second = len(generated_urls) / generation_time if generation_time > 0 else 0
                    logger.info(f"      Generated {len(generated_urls)} URLs in {generation_time:.2f}s ({urls_per_second:.1f} URLs/s)")
                    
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
                        'generation_time': generation_time,
                        'urls_per_second': urls_per_second,
                        'timestamp': timestamp
                    }
                    results.append(result)
                    
                    # Clear GPU memory if not preloading
                    if not preload_models and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        gc.collect()
        
        # Save results
        self._save_results_fixed(results, timestamp)
        logger.info("Fixed validation completed!")
        
        return results
    
    def _save_results_fixed(self, results: List[Dict], timestamp: str):
        """Save validation results with performance metrics"""
        
        # Save detailed results
        detailed_file = self.results_dir / f"fixed_spring_validation_{timestamp}.json"
        with open(detailed_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # Create summary with performance metrics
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
                'avg_url_length': sum(len(url) for url in result['generated_urls']) / len(result['generated_urls']) if result['generated_urls'] else 0,
                'generation_time': result.get('generation_time', 0),
                'urls_per_second': result.get('urls_per_second', 0)
            })
        
        df = pd.DataFrame(summary_data)
        summary_file = self.results_dir / f"fixed_spring_validation_summary_{timestamp}.csv"
        df.to_csv(summary_file, index=False)
        
        # Performance summary
        if summary_data:
            avg_urls_per_second = df['urls_per_second'].mean()
            total_time = df['generation_time'].sum()
            logger.info(f"Performance Summary:")
            logger.info(f"  Average generation speed: {avg_urls_per_second:.1f} URLs/second")
            logger.info(f"  Total generation time: {total_time:.2f} seconds")
        
        logger.info(f"Results saved:")
        logger.info(f"  Detailed: {detailed_file}")
        logger.info(f"  Summary: {summary_file}")

def main():
    # Initialize fixed validator
    validator = FixedSpringValidator()
    
    # Run fixed validation with your models
    results = validator.run_validation_fixed(
        num_websites=3,  # Test 3 websites
        num_routes_per_website=1,  # 1 route per website
        num_generations=10,  # 10 generations per route (reduced for testing)
        batch_size=4,  # Process 4 prompts at once
        preload_models=False,  # Don't preload to save memory
        max_models=2  # Test only 2 models for speed
    )
    
    logger.info(f"Fixed validation completed with {len(results)} test cases")

if __name__ == "__main__":
    main() 
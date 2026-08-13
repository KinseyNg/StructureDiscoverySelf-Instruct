#!/usr/bin/env python3
"""
Complete Live HTTP Test with Model Loading

This script loads fine-tuned SLM models, generates paths using the same logic
as offline validation, and tests them against the live HTTP emulator.

Usage:
    python run_live_test.py --model-dir /path/to/model --port 8080
"""

import argparse
import glob
import json
import logging
import requests
import time
import random
import torch
from pathlib import Path
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelPathGenerator:
    """
    Loads a fine-tuned SLM and generates paths using the same logic as offline validation.
    """
    
    def __init__(self, model_dir, device='cuda'):
        self.device = device
        self.model_dir = Path(model_dir)
        
        logger.info(f"Loading model from {model_dir}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
            device_map=device if device == 'cuda' else None
        )
        
        if device == 'cuda':
            self.model = self.model.to(device)
        
        self.model.eval()
        logger.info("Model loaded successfully")
    
    def generate_paths(self, starting_path, num_generations, max_new_tokens=50, temperature=0.7, repo_name=None):
        """
        Generate paths using the same logic as offline validation.
        
        Args:
            starting_path: The starting path for generation
            num_generations: Number of paths to generate
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            list: Generated paths
        """
        generated_paths = []
        
        for _ in range(num_generations):
            # Format input the same way as offline validation
            input_text = f"Input:\n{starting_path}\n\nOutput:"
            
            # Tokenize
            inputs = self.tokenizer(input_text, return_tensors="pt")
            
            if self.device == 'cuda':
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract paths from output (same parsing logic as offline)
            paths = self._extract_paths(generated_text)
            generated_paths.extend(paths)
        
        return generated_paths[:num_generations]
    
    def _extract_paths(self, text):
        """
        Extract paths from generated text using the same logic as offline validation.
        Only extracts paths from the Output section.
        """
        paths = []
        
        # Find the Output section
        output_section = False
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                continue
            
            # Mark when we're in the Output section
            if line.startswith('Output:'):
                output_section = True
                continue
            
            # Skip Input section
            if line.startswith('Input:'):
                output_section = False
                continue
            
            # Only process lines in Output section
            if not output_section:
                continue
            
            # Extract path (remove "GET " prefix if present)
            if line.startswith('GET '):
                line = line[4:]
            elif line.startswith('POST '):
                line = line[5:]
            elif line.startswith('PUT '):
                line = line[4:]
            elif line.startswith('DELETE '):
                line = line[7:]
            
            # Ensure path starts with /
            if not line.startswith('/'):
                line = '/' + line
            
            paths.append(line)
        
        return paths


class OfflinePathGenerator:
    """
    Loads pre-generated paths from existing validation JSON files instead of
    running a model. This lets the live HTTP test reproduce the exact same
    candidates used in offline validation.
    """
    
    def __init__(self, results_dir, model_name=None):
        self.results_dir = Path(results_dir)
        self.model_name = model_name
        # Index result files by target repository (metadata.website)
        self.repo_results = self._index_results()
        logger.info(f"Indexed offline results for {len(self.repo_results)} repositories")
    
    def _index_results(self):
        repo_results = {}
        pattern = str(self.results_dir / "**" / "*.json")
        for result_file in glob.glob(pattern, recursive=True):
            try:
                with open(result_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                metadata = data.get('metadata', {})
                website = metadata.get('website')
                model = metadata.get('model', '')
                if not website:
                    continue
                if self.model_name and self.model_name not in model:
                    continue
                repo_results.setdefault(website, []).append(result_file)
            except Exception as e:
                logger.debug(f"Skipping {result_file}: {e}")
        return repo_results
    
    def generate_paths(self, starting_path, num_generations, repo_name=None):
        """Return up to num_generations pre-generated paths for the repository."""
        # starting_path is not used for selection; we treat it as the repo key
        repo_name = repo_name or (starting_path.strip('/').split('/')[-1] if starting_path else None)
        if not repo_name or repo_name not in self.repo_results:
            return []
        
        # Collect all extracted URLs from indexed result files for this repo
        all_urls = []
        for result_file in self.repo_results[repo_name]:
            try:
                with open(result_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                urls = data.get('generated_data', {}).get('extracted_urls', [])
                all_urls.extend(urls)
            except Exception as e:
                logger.debug(f"Error reading {result_file}: {e}")
        
        # Deduplicate while preserving order, then shuffle and truncate
        seen = set()
        unique_urls = []
        for url in all_urls:
            if url not in seen:
                seen.add(url)
                unique_urls.append(url)
        
        random.shuffle(unique_urls)
        return unique_urls[:num_generations]


class LiveHTTPTestRunner:
    """
    Runs live HTTP tests against the Spring Boot emulator.
    """
    
    def __init__(self, emulator_url, spring_data_dir, output_dir):
        self.emulator_url = emulator_url.rstrip('/')
        self.spring_data_dir = Path(spring_data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load validation repositories
        self.repositories = self._load_repositories()
        
        # Results storage
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'emulator_url': emulator_url,
            'repositories': {},
            'summary': {
                'total_repositories': 0,
                'total_runs': 0,
                'total_generated': 0,
                'total_matched': 0,
                'overall_success_rate': 0.0
            }
        }
    
    def _load_repositories(self):
        """Load repository information from JSON files."""
        repositories = []
        
        for json_file in self.spring_data_dir.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                repository = data.get('repository', json_file.stem)
                route_files = data.get('routeFiles', [])
                
                # Extract routes
                routes = []
                for route_file in route_files:
                    for route in route_file.get('routes', []):
                        path = route.get('path', '')
                        if path:
                            routes.append(path)
                
                if routes:
                    repositories.append({
                        'name': repository,
                        'routes': routes,
                        'route_count': len(routes)
                    })
            
            except Exception as e:
                logger.error(f"Error loading {json_file}: {e}")
        
        logger.info(f"Loaded {len(repositories)} repositories")
        return repositories
    
    def _check_emulator_health(self):
        """Check if emulator is running and healthy."""
        try:
            response = requests.get(f"{self.emulator_url}/health", timeout=5)
            if response.status_code == 200:
                data = response.json()
                logger.info(f"Emulator health check: {data}")
                return True
        except Exception as e:
            logger.error(f"Emulator health check failed: {e}")
        
        return False
    
    def _test_path_live(self, path, repo_name=None):
        """
        Test a single path against the live emulator.
        
        Args:
            path: URL path to test
            repo_name: Optional repository name to scope the match to that repo
        
        Returns:
            tuple: (matched: bool, status_code: int, response_time: float)
        """
        start_time = time.time()
        
        try:
            # Make HTTP request to emulator, scoping to the target repository
            url = f"{self.emulator_url}{path}"
            params = {}
            if repo_name:
                params['repo'] = repo_name
            response = requests.get(url, params=params, timeout=10)
            
            response_time = time.time() - start_time
            matched = (response.status_code == 200)
            
            return matched, response.status_code, response_time
        
        except Exception as e:
            logger.error(f"Error testing path {path}: {e}")
            return False, 0, 0.0
    
    def run_test_for_repository(self, generator, repository, model_name, num_runs, budget_multiplier):
        """
        Run live HTTP test for a single repository.
        """
        repo_name = repository['name']
        routes = repository['routes']
        route_count = repository['route_count']
        
        logger.info(f"Testing {repo_name} with {model_name}")
        logger.info(f"  Routes: {route_count}, Runs: {num_runs}, Budget: {route_count * budget_multiplier}")
        
        repo_results = {
            'name': repo_name,
            'model': model_name,
            'route_count': route_count,
            'runs': []
        }
        
        total_generated = 0
        total_matched = 0
        
        for run_idx in range(num_runs):
            logger.info(f"  Run {run_idx + 1}/{num_runs}")
            
            # Select random starting path
            starting_path = random.choice(routes)
            
            # Generate paths using the model
            num_generations = route_count * budget_multiplier
            generated_paths = generator.generate_paths(starting_path, num_generations, repo_name=repo_name)
            
            # Test each generated path
            run_results = {
                'run_number': run_idx + 1,
                'starting_path': starting_path,
                'generated_count': len(generated_paths),
                'matched_count': 0,
                'matched_paths': [],
                'total_response_time': 0.0
            }
            
            for path in generated_paths:
                matched, status_code, response_time = self._test_path_live(path, repo_name=repo_name)
                
                run_results['total_response_time'] += response_time
                
                if matched:
                    run_results['matched_count'] += 1
                    run_results['matched_paths'].append(path)
            
            total_generated += run_results['generated_count']
            total_matched += run_results['matched_count']
            
            repo_results['runs'].append(run_results)
            
            logger.info(f"    Generated: {run_results['generated_count']}, Matched: {run_results['matched_count']}")
        
        # Calculate repository summary
        repo_results['summary'] = {
            'total_generated': total_generated,
            'total_matched': total_matched,
            'success_rate': total_matched / total_generated if total_generated > 0 else 0.0,
            'avg_response_time': sum(r['total_response_time'] for r in repo_results['runs']) / total_generated if total_generated > 0 else 0.0
        }
        
        logger.info(f"  Success rate: {repo_results['summary']['success_rate']:.2%}")
        
        return repo_results
    
    def run_all_tests(self, generator, model_name, num_runs, budget_multiplier):
        """
        Run live HTTP tests for all repositories.
        """
        logger.info(f"Starting live HTTP tests")
        logger.info(f"Model: {model_name}")
        logger.info(f"Repositories: {len(self.repositories)}")
        logger.info(f"Runs per repository: {num_runs}")
        logger.info(f"Budget multiplier: {budget_multiplier}x")
        
        # Check emulator health
        if not self._check_emulator_health():
            logger.error("Emulator is not running or not healthy")
            return False
        
        # Run tests
        self.results['repositories'][model_name] = {}
        
        for repo in self.repositories:
            repo_results = self.run_test_for_repository(
                generator, repo, model_name, num_runs, budget_multiplier
            )
            
            self.results['repositories'][model_name][repo['name']] = repo_results
        
        # Calculate overall summary
        total_generated = 0
        total_matched = 0
        
        for repo_name, repo_data in self.results['repositories'][model_name].items():
            total_generated += repo_data['summary']['total_generated']
            total_matched += repo_data['summary']['total_matched']
        
        self.results['summary'] = {
            'total_repositories': len(self.repositories),
            'total_runs': len(self.repositories) * num_runs,
            'total_generated': total_generated,
            'total_matched': total_matched,
            'overall_success_rate': total_matched / total_generated if total_generated > 0 else 0.0
        }
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Live HTTP Test Summary")
        logger.info(f"{'='*80}")
        logger.info(f"Total repositories: {self.results['summary']['total_repositories']}")
        logger.info(f"Total runs: {self.results['summary']['total_runs']}")
        logger.info(f"Total generated: {self.results['summary']['total_generated']}")
        logger.info(f"Total matched: {self.results['summary']['total_matched']}")
        logger.info(f"Overall success rate: {self.results['summary']['overall_success_rate']:.2%}")
        
        return True
    
    def save_results(self):
        """Save results to JSON file."""
        output_file = self.output_dir / f"live_http_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {output_file}")
        return output_file


def main():
    parser = argparse.ArgumentParser(description='Complete Live HTTP Test with Model Loading')
    parser.add_argument(
        '--model-dir',
        type=str,
        default=None,
        help='Directory containing the fine-tuned model'
    )
    parser.add_argument(
        '--model-name',
        type=str,
        default=None,
        help='Name of the model (e.g., phi-2, tinyllama)'
    )
    parser.add_argument(
        '--use-offline-results',
        action='store_true',
        help='Use pre-generated paths from existing validation JSON files instead of loading a model'
    )
    parser.add_argument(
        '--offline-results-dir',
        type=str,
        default=None,
        help='Directory containing validation result JSON files (used with --use-offline-results)'
    )
    parser.add_argument(
        '--emulator-url',
        type=str,
        default='http://localhost:8080',
        help='URL of the Spring Boot emulator (default: http://localhost:8080)'
    )
    parser.add_argument(
        '--spring-data-dir',
        type=str,
        required=True,
        help='Directory containing Spring route JSON files'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='live_http_results',
        help='Directory to save results (default: live_http_results)'
    )
    parser.add_argument(
        '--runs',
        type=int,
        default=5,
        help='Number of runs per repository (default: 5)'
    )
    parser.add_argument(
        '--budget-multiplier',
        type=int,
        default=10,
        help='Budget multiplier (10x routes, default: 10)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to run model on (default: cuda)'
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.use_offline_results:
        if not args.offline_results_dir:
            parser.error("--offline-results-dir is required when using --use-offline-results")
        if not args.model_name:
            parser.error("--model-name is required when using --use-offline-results")
        generator = OfflinePathGenerator(args.offline_results_dir, model_name=args.model_name)
    else:
        if not args.model_dir or not args.model_name:
            parser.error("--model-dir and --model-name are required unless using --use-offline-results")
        generator = ModelPathGenerator(args.model_dir, device=args.device)
    
    # Create test runner
    runner = LiveHTTPTestRunner(
        emulator_url=args.emulator_url,
        spring_data_dir=args.spring_data_dir,
        output_dir=args.output_dir
    )
    
    # Run tests
    success = runner.run_all_tests(
        generator=generator,
        model_name=args.model_name,
        num_runs=args.runs,
        budget_multiplier=args.budget_multiplier
    )
    
    if success:
        # Save results
        output_file = runner.save_results()
        logger.info(f"\nAll results saved to {output_file}")
    else:
        logger.error("Tests failed")
        sys.exit(1)


if __name__ == '__main__':
    main()

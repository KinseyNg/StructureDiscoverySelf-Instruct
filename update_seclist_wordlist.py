#!/usr/bin/env python3
"""
SecLists Wordlist Updater
Automatically downloads and updates sensitive keywords from SecLists on GitHub
"""

import requests
import re
from pathlib import Path
from typing import List, Set

class SecListsUpdater:
    def __init__(self, wordlist_path: str = "sensitive_keywords_wordlist.txt"):
        self.wordlist_path = Path(wordlist_path)
        self.base_url = "https://raw.githubusercontent.com/danielmiessler/SecLists/master"
        self.sensitive_patterns = [
            # Authentication & Authorization
            r"^(admin|user|auth|login|password|token|session|oauth|jwt|bearer|register|signup|signin|signout|logout|logon)$",
            # User Management
            r"^(profile|account|settings|permissions|roles|access|control|manage|management|administrator|moderator|superuser)$",
            # System & Configuration
            r"^(system|config|configuration|setup|init|initialize|install|uninstall|update|upgrade|patch|maintenance|status|health|version|info|details)$",
            # Database & Storage
            r"^(database|db|sql|mysql|postgresql|mongodb|redis|backup|restore|migrate|migration|schema|table|collection|dump|export|import|sync|replicate)$",
            # API & Endpoints
            r"^(api|rest|endpoint|route|path|url|uri|websocket|graphql|soap|rpc|service|microservice|gateway|proxy|loadbalancer)$",
            # File Operations
            r"^(file|files|upload|uploads|download|downloads|delete|remove|modify|edit|create|add|insert|update|change|replace|rename|move|copy|paste|cut)$",
            # Security & Monitoring
            r"^(security|audit|log|logs|logging|monitor|monitoring|debug|debugging|test|testing|development|dev|staging|prod|production|qa|quality|assurance)$",
            # Data & Information
            r"^(data|information|content|document|documents|report|reports|analytics|statistics|metrics|dashboard|console|terminal|shell|command|execute|run|start|stop|restart)$",
            # Network & Infrastructure
            r"^(network|infrastructure|server|servers|host|hosts|port|ports|firewall|vpn|ssl|tls|certificate|cert|key|public|private|internal|external|dmz)$",
            # Business & Administrative
            r"^(billing|invoice|payment|payments|order|orders|cart|checkout|customer|customers|client|clients|vendor|vendors|supplier|suppliers|employee|employees|staff|hr|human|resources)$",
            # Development & Testing
            r"^(development|dev|test|testing|qa|staging|production|prod|build|deploy|deployment|ci|cd|pipeline|workflow|automation|script|scripts|cron|scheduled|task|tasks|job|jobs|worker|workers)$",
            # Sensitive Operations
            r"^(reset|recovery|restore|backup|migrate|sync|export|import|delete|remove|purge|clear|wipe|format|initialize|setup|install|uninstall|upgrade|downgrade)$"
        ]
    
    def download_wordlist(self, url: str) -> List[str]:
        """Download wordlist from URL and return list of words"""
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            words = []
            for line in response.text.split('\n'):
                word = line.strip()
                if word and not word.startswith('#'):
                    words.append(word.lower())
            return words
        except Exception as e:
            print(f"❌ Error downloading {url}: {e}")
            return []
    
    def is_sensitive_keyword(self, word: str) -> bool:
        """Check if a word matches sensitive keyword patterns"""
        for pattern in self.sensitive_patterns:
            if re.match(pattern, word.lower()):
                return True
        return False
    
    def filter_sensitive_keywords(self, words: List[str]) -> Set[str]:
        """Filter words to only include sensitive keywords"""
        sensitive_words = set()
        for word in words:
            if self.is_sensitive_keyword(word):
                sensitive_words.add(word.lower())
        return sensitive_words
    
    def update_wordlist(self) -> bool:
        """Update the sensitive keywords wordlist from SecLists"""
        print("🔄 Updating sensitive keywords wordlist from SecLists...")
        
        # URLs to download from SecLists
        seclist_urls = [
            f"{self.base_url}/Discovery/Web-Content/common.txt",
            f"{self.base_url}/Discovery/Web-Content/common-api-endpoints-mazen160.txt",
            f"{self.base_url}/Discovery/Web-Content/DirBuster-2007_directory-list-2.3-medium.txt",
            f"{self.base_url}/Discovery/Web-Content/combined_directories.txt"
        ]
        
        all_sensitive_words = set()
        
        # Download and process each wordlist
        for url in seclist_urls:
            print(f"  📥 Downloading: {url.split('/')[-1]}")
            words = self.download_wordlist(url)
            if words:
                sensitive_words = self.filter_sensitive_keywords(words)
                all_sensitive_words.update(sensitive_words)
                print(f"    ✅ Found {len(sensitive_words)} sensitive keywords")
            else:
                print(f"    ⚠️  No words found")
        
        if not all_sensitive_words:
            print("❌ No sensitive keywords found from any source")
            return False
        
        # Sort keywords for better organization
        sorted_keywords = sorted(all_sensitive_words)
        
        # Create the wordlist file
        try:
            with open(self.wordlist_path, 'w', encoding='utf-8') as f:
                f.write("# Sensitive Keywords Wordlist - Auto-generated from SecLists\n")
                f.write("# Source: https://github.com/danielmiessler/SecLists\n")
                f.write(f"# Generated: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("# Total keywords: {len(sorted_keywords)}\n\n")
                
                # Group keywords by category
                categories = {
                    'Authentication & Authorization': ['admin', 'user', 'auth', 'login', 'password', 'token', 'session', 'oauth', 'jwt', 'bearer', 'register', 'signup', 'signin', 'signout', 'logout', 'logon'],
                    'User Management': ['profile', 'account', 'settings', 'permissions', 'roles', 'access', 'control', 'manage', 'management', 'administrator', 'moderator', 'superuser'],
                    'System & Configuration': ['system', 'config', 'configuration', 'setup', 'init', 'initialize', 'install', 'uninstall', 'update', 'upgrade', 'patch', 'maintenance', 'status', 'health', 'version', 'info', 'details'],
                    'Database & Storage': ['database', 'db', 'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'backup', 'restore', 'migrate', 'migration', 'schema', 'table', 'collection', 'dump', 'export', 'import', 'sync', 'replicate'],
                    'API & Endpoints': ['api', 'rest', 'endpoint', 'route', 'path', 'url', 'uri', 'websocket', 'graphql', 'soap', 'rpc', 'service', 'microservice', 'gateway', 'proxy', 'loadbalancer'],
                    'File Operations': ['file', 'files', 'upload', 'uploads', 'download', 'downloads', 'delete', 'remove', 'modify', 'edit', 'create', 'add', 'insert', 'update', 'change', 'replace', 'rename', 'move', 'copy', 'paste', 'cut'],
                    'Security & Monitoring': ['security', 'audit', 'log', 'logs', 'logging', 'monitor', 'monitoring', 'debug', 'debugging', 'test', 'testing', 'development', 'dev', 'staging', 'prod', 'production', 'qa', 'quality', 'assurance'],
                    'Data & Information': ['data', 'information', 'content', 'document', 'documents', 'report', 'reports', 'analytics', 'statistics', 'metrics', 'dashboard', 'console', 'terminal', 'shell', 'command', 'execute', 'run', 'start', 'stop', 'restart'],
                    'Network & Infrastructure': ['network', 'infrastructure', 'server', 'servers', 'host', 'hosts', 'port', 'ports', 'firewall', 'vpn', 'ssl', 'tls', 'certificate', 'cert', 'key', 'public', 'private', 'internal', 'external', 'dmz'],
                    'Business & Administrative': ['billing', 'invoice', 'payment', 'payments', 'order', 'orders', 'cart', 'checkout', 'customer', 'customers', 'client', 'clients', 'vendor', 'vendors', 'supplier', 'suppliers', 'employee', 'employees', 'staff', 'hr', 'human', 'resources'],
                    'Development & Testing': ['development', 'dev', 'test', 'testing', 'qa', 'staging', 'production', 'prod', 'build', 'deploy', 'deployment', 'ci', 'cd', 'pipeline', 'workflow', 'automation', 'script', 'scripts', 'cron', 'scheduled', 'task', 'tasks', 'job', 'jobs', 'worker', 'workers'],
                    'Sensitive Operations': ['reset', 'recovery', 'restore', 'backup', 'migrate', 'sync', 'export', 'import', 'delete', 'remove', 'purge', 'clear', 'wipe', 'format', 'initialize', 'setup', 'install', 'uninstall', 'upgrade', 'downgrade']
                }
                
                # Write categorized keywords
                for category, keywords in categories.items():
                    f.write(f"# {category}\n")
                    for keyword in keywords:
                        if keyword in sorted_keywords:
                            f.write(f"{keyword}\n")
                    f.write("\n")
                
                # Write any remaining keywords that don't fit categories
                remaining_keywords = sorted_keywords.copy()
                for keywords in categories.values():
                    for keyword in keywords:
                        if keyword in remaining_keywords:
                            remaining_keywords.remove(keyword)
                
                if remaining_keywords:
                    f.write("# Additional Sensitive Keywords\n")
                    for keyword in remaining_keywords:
                        f.write(f"{keyword}\n")
                    f.write("\n")
                
                f.write("# Add your custom sensitive keywords below:\n")
                f.write("# Example:\n")
                f.write("# internal\n")
                f.write("# secret\n")
                f.write("# confidential\n")
                f.write("# private\n")
                f.write("# restricted\n")
                f.write("# sensitive\n")
                f.write("# classified\n")
                f.write("# proprietary\n")
            
            print(f"✅ Wordlist updated successfully!")
            print(f"   File: {self.wordlist_path}")
            print(f"   Total keywords: {len(sorted_keywords)}")
            return True
            
        except Exception as e:
            print(f"❌ Error writing wordlist file: {e}")
            return False
    
    def show_statistics(self):
        """Show statistics about the current wordlist"""
        if not self.wordlist_path.exists():
            print(f"❌ Wordlist file not found: {self.wordlist_path}")
            return
        
        try:
            with open(self.wordlist_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            total_lines = len(lines)
            comment_lines = len([line for line in lines if line.strip().startswith('#')])
            keyword_lines = len([line for line in lines if line.strip() and not line.strip().startswith('#')])
            
            print(f"📊 Wordlist Statistics:")
            print(f"   File: {self.wordlist_path}")
            print(f"   Total lines: {total_lines}")
            print(f"   Comments: {comment_lines}")
            print(f"   Keywords: {keyword_lines}")
            
            # Show some sample keywords
            keywords = [line.strip() for line in lines if line.strip() and not line.strip().startswith('#')]
            if keywords:
                print(f"   Sample keywords: {', '.join(keywords[:10])}")
                if len(keywords) > 10:
                    print(f"   ... and {len(keywords) - 10} more")
            
        except Exception as e:
            print(f"❌ Error reading wordlist file: {e}")

def main():
    """Main function"""
    print("🔐 SecLists Wordlist Updater")
    print("=" * 40)
    
    updater = SecListsUpdater()
    
    import sys
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        if command == "update":
            updater.update_wordlist()
        elif command == "stats":
            updater.show_statistics()
        elif command == "help":
            print("Usage:")
            print("  python3 update_seclist_wordlist.py [command]")
            print("\nCommands:")
            print("  update  - Update wordlist from SecLists (default)")
            print("  stats   - Show wordlist statistics")
            print("  help    - Show this help message")
        else:
            print(f"❌ Unknown command: {command}")
            print("Use 'help' to see available commands")
    else:
        # Default action: update wordlist
        updater.update_wordlist()
        print("\n" + "=" * 40)
        updater.show_statistics()

if __name__ == "__main__":
    main()

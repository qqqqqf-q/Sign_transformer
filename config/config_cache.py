_cached_config = None
_cached_config_type = None


def get_cached_config():
    """获取缓存的配置"""
    global _cached_config, _cached_config_type

    if _cached_config is None:
        from .config_selector import load_optimal_config
        _cached_config, _cached_config_type = load_optimal_config('auto')

    return _cached_config, _cached_config_type


def clear_config_cache():
    """清除配置缓存"""
    global _cached_config, _cached_config_type
    _cached_config = None
    _cached_config_type = None
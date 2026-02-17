from urllib.parse import urlparse,parse_qs
def extract_video_id(url: str) -> str | None:
    parsed = urlparse(url)
    query_params = parse_qs(parsed.query) # parse query params  from normal text to the dict
    return query_params.get("v", [None])[0] #getting first element since this is list like ['DRwYhxVNwzU'] 
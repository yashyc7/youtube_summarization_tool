from youtube_transcript_api import YouTubeTranscriptApi


input_value = 'sVcwVQRHIc8'



result = YouTubeTranscriptApi().fetch(video_id=input_value,languages=['en'])

for snippet in result : 
    print(snippet.text)


# so it mean the fetched_transcript is like the list to us 


 
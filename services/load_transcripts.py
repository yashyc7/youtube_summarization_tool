from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound


def get_transcript(video_id):

    try:
        transcript_list = YouTubeTranscriptApi().fetch(
            video_id=video_id, languages=["en"]
        )

        transcript_text = ""

        for transcript in transcript_list:
            transcript_text = transcript_text + transcript.text

        return transcript_text

    except NoTranscriptFound:
        return "please use the english video for getting summarisation"

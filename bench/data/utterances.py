UTTS = [
"um so the meeting is on tuesday no wait wednesday at three pm",
"hey can you send me the report uh by end of day",
"i think we should like move the launch to next week",
"please remind me to call the dentist tomorrow morning",
"the new build is failing on the staging server again",
"so basically the cache is stale and we need to invalidate it",
"let's schedule a review for friday um actually thursday afternoon",
"thanks for the update i will take a look tonight",
"can you add the dictionary entries for kubernetes and postgres",
"the invoice total is four hundred and twenty dollars",
"uh i wanted to ask whether the deadline is still monday",
"we need to fix the login bug before the demo",
"write a short summary of the latency results for the team",
"okay so first we capture audio then we run voice activity detection",
"tell sarah that the design review moved to ten thirty",
"i will be late by like fifteen minutes no make that twenty",
"the model returns the first token in a few hundred milliseconds",
"please update the readme with the new install steps",
"um good morning everyone let's get started with the agenda",
"send the draft to the editor and copy the whole team",
]

# Four sentences for the long dictation test. make_audio.py joins them with
# 800 ms of silence between sentences to build bench/data/long.wav.
LONG_SENTENCES = [
    "first i want to summarize where the project stands after this week",
    "the audio capture and the voice activity detection are both working",
    "next we need to measure how long the transcription takes after release",
    "finally i will write up the results and share them with the team",
]

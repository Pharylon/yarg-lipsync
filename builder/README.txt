lipsync-builder
===============

Makes lipsync for songs that have none, so the singer in YARG mouths the words. It reads the
lyrics and vocal notes in a song's notes.mid and writes a lipsync file in the style of Rock
Band 3 into the song's folder. YARG picks the file up the next time the song starts; no rescan
is needed.


How to use it
-------------

One song: give it the song's folder (the folder that holds notes.mid).

    lipsync-builder "D:\Songs\Some Artist - Some Song"

Many songs: give it any folder above your songs. It works through every song under it.

    lipsync-builder "D:\Songs"

In Windows you can also drag a folder onto lipsync-builder.exe.
In Linux and macOS, run it from a terminal:  ./lipsync-builder ~/Songs

A song takes well under a second. At the end it lists how many songs it wrote and why it
skipped the rest.


What it leaves alone
--------------------

- A song that already has lipsync (a .milo_xbox, .milo or .voc file in its folder) is never
  touched. Rock Band's own lipsync is better than this program's.
- It only ever writes one file per song: generated-lipsync.milo_xbox.
- Run it again and it skips the songs it has already done.


Options
-------

  --force      Make the files this program wrote earlier again.
  --dry-run    Only say what would be written.
  --clean      Delete every file this program wrote under the folders, and do nothing else.
  --verbose    List every song, not only the ones written.
  --help       Show the usage.
  --version    Show the version.


What it cannot do
-----------------

- It needs a notes.mid with a vocal part (PART VOCALS, or HARM1 if there is none). Songs with
  no charted vocals are skipped.
- Songs charted as notes.chart, and songs packed into .sng or Rock Band console files, are not
  read.
- It knows English pronunciation. Lyrics in other languages are guessed from their spelling, so
  the mouth will move in time but the shapes will be rougher.
- It makes lipsync for the lead singer only.
- The brows and blinks are drawn at random to look alive; they do not follow the music.


How it works
------------

The lyrics are looked up in the CMU Pronouncing Dictionary to get their sounds, and the sounds
are laid out in time along the vocal notes. A small neural network trained on existing lipsync
turns that into mouth shapes. Everything it needs is inside the program; it does not use the
internet, the song's audio or a graphics card.


Licences
--------

See LICENSES.txt for the notices of the CMU Pronouncing Dictionary and the .NET runtime, which
are built into the program.

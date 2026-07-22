# Let LaTeX find the poster's bundled style files in sty/.
# Build the poster with:  latexmk -pdf main.tex
$ENV{'TEXINPUTS'} = './sty//:' . ($ENV{'TEXINPUTS'} // '');

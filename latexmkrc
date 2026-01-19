$pdf_mode = 1; # Use pdflatex/lualatex to generate PDF directly
$pdflatex = 'lualatex -interaction=nonstopmode -synctex=1 %O %S';
$bibtex = 'upbibtex';
$makeindex = 'upmendex %O -o %D %S';